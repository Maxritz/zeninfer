// ZenInfer Direct3D 12.1 compute backend.
//
// Scope: the Q8_0 matrix-vector (decode) and matrix-matrix (prefill) products that
// dominate both phases. Everything else stays on the CPU, so the transformer logic
// is untouched and the backend can always fall back.
//
// Why this is worth doing: decode re-reads the entire weight file once per token
// (~1.32 GB for Llama-3.2-1B-Q8_0) from DDR4. The same stream served from GDDR6 is
// an order of magnitude faster, provided the weights are repacked into VRAM once.

#ifdef ZEN_HAS_D3D12

#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include <windows.h>
#include <winver.h>  // VS_FIXEDFILEINFO for staged_agility_version()

#include <intrin.h>

#include <d3d12.h>
#include <dxgi1_6.h>
#include <wrl/client.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdlib>
#include <cstdio>
#include <iostream>
#include <cstring>
#include <map>
#include <limits>
#include <mutex>
#include <string>
#include <unordered_map>
#include <vector>

#include "q8_0_gemm_cso.h"
#include "q8_0_gemm_q4k_cso.h"
#include "q1_0_gemm_cso.h"
#include "q6_k_gemm_cso.h"
#include "q8_0_gemm_sh_cso.h"
#include "q8_0_gemm_v2_cso.h"
#include "q8_0_gemm_v3_cso.h"
#include "q8_0_gemm_t_cso.h"
#include "q8_0_gemm_fused_cso.h"
#include "q8_0_gemm_rt_cso.h"
#include "q8_0_gemm_fused_cso.h"
#include "q8_0_gemm_dp4a_cso.h"
#include "q8_0_gemm_i8_cso.h"
#include "q8_0_gemm_i8_split_cso.h"
#include "q8_0_gemm_i8_reduce_cso.h"
#include "q8_0_gemm_i8_pq_cso.h"
#include "q8_0_gemm_i8_prep_cso.h"
#include "q8_0_gemv_dp4a_cso.h"
#include "quantize_acts_cso.h"
#include "q8_0_gemv_fp32_cso.h"
#include "silu_mul_cso.h"
#include "addn_cso.h"
#include "rmsnorm_cso.h"
#include "qk_norm_cso.h"
#include "rope_cso.h"
#include "rope_prefill_cso.h"
#include "attention_cso.h"
#include "attention2_cso.h"
#include "attention3_cso.h"
#include "rmsnorm_fuseq_cso.h"
#include "silu_fuseq_cso.h"
#include "attention_fuseq_cso.h"
#include "flash_attention_cso.h"
#include "flash_attention_tile_cso.h"
#include "flash_attention_keys_cso.h"
#include "flash_attention_keys64_cso.h"

// Query tokens per workgroup of shaders/flash_attention_tile.hlsl, taken from the same
// header the shader includes, so the dispatch grid and the kernel's block size cannot
// drift apart (which would silently cover the wrong number of tokens).
#include "../../../shaders/flash_attention_common.h"
namespace {
constexpr std::uint32_t kFlashTokensPerWorkgroup = ZEN_FLASH_TOKENS_PER_WORKGROUP;
}

#include "zen/compute_pool.h"
#include "zen/resource_governor.h"
#include "flash_attention_cso.h"
#include "repack.h"
#include "zen/d3d12_backend.h"
#include "zen/diagnostics.h"
#if defined(ZEN_HAS_DSTORAGE)
namespace zen::d3d12 { bool dstorage_compare_host_reads(const wchar_t*, std::uint64_t, std::uint64_t*, std::uint64_t*, std::uint64_t*) noexcept; }
namespace zen::d3d12 { bool dstorage_read_upload_heap(void*, const wchar_t*, std::uint64_t, std::uint64_t*, std::uint64_t*, std::uint64_t*) noexcept; }
#endif
#include "zen/kernels.h"

using Microsoft::WRL::ComPtr;

namespace zen::d3d12 {

// STRACE-style breadcrumb tracing for D3D12 backend
static inline void d3d12_trace(const char* comp, const char* evt, const char* fmt, ...) {
    const char* trace = std::getenv("ZEN_D3D12_TRACE");
    if (!trace || trace[0] != '1') return;
    va_list args;
    va_start(args, fmt);
    std::fprintf(stderr, "STRACE component=%s event=%s ", comp, evt);
    std::vfprintf(stderr, fmt, args);
    std::fprintf(stderr, "\n");
    va_end(args);
}

static inline void d3d12_trace_scope(const char* comp, const char* evt, const char* fmt, ...) {
    const char* trace = std::getenv("ZEN_D3D12_TRACE");
    if (!trace || trace[0] != '1') return;
    va_list args;
    va_start(args, fmt);
    std::fprintf(stderr, "STRACE component=%s event=%s:enter ", comp, evt);
    std::vfprintf(stderr, fmt, args);
    std::fprintf(stderr, "\n");
    va_end(args);
}

static inline void d3d12_trace_scope_end(const char* comp, const char* evt) {
    const char* trace = std::getenv("ZEN_D3D12_TRACE");
    if (!trace || trace[0] != '1') return;
    std::fprintf(stderr, "STRACE component=%s event=%s:exit\n", comp, evt);
}

// Auto RAII scope timer
struct TraceScope {
    const char* comp;
    const char* evt;
    TraceScope(const char* c, const char* e, const char* fmt, ...) : comp(c), evt(e) {
        va_list args;
        va_start(args, fmt);
        d3d12_trace_scope(comp, evt, fmt, args);
        va_end(args);
    }
    ~TraceScope() { d3d12_trace_scope_end(comp, evt); }
};

#define STRACE(comp, evt, fmt, ...) d3d12_trace(comp, evt, fmt, __VA_ARGS__)
#define STRACE_SCOPE(comp, evt, fmt, ...) TraceScope __ts_##__LINE__(comp, evt, fmt, __VA_ARGS__)

// Defined in agility_export.cpp. Declared outside the anonymous namespace so the
// reference below binds to the exported object rather than a new internal symbol.
unsigned agility_version() noexcept;

// ============================================================================
// D3D12 Feature Support Detection (Agility SDK 1.722+)
// ============================================================================

struct D3D12FeatureSupport {
    // OPTIONS12
    bool enhanced_barriers = false;
    bool relaxed_format_casting = false;
    
    // OPTIONS13
    bool unrestricted_buffer_texture_copy = false;
    bool unrestricted_vertex_alignment = false;
    
    // OPTIONS14
    bool advanced_texture_ops = false;
    bool writeable_msaa = false;
    
    // OPTIONS15
    bool triangle_fan = false;
    bool dynamic_index_buffer_strip = false;
    
    // OPTIONS16
    bool dynamic_depth_bias = false;
    bool gpu_upload_heap = false;
    
    // OPTIONS17
    bool non_normalized_samplers = false;
    bool manual_write_tracking = false;
    
    // OPTIONS18
    bool render_passes_valid = false;
    
    // OPTIONS19
    bool mismatching_output_dims = false;
    bool compute_only_custom_heap = false;
    
    // OPTIONS20
    bool compute_only_write_watch = false;
    
    // OPTIONS21
    int work_graphs_tier = 0;  // 0=unsupported, 10=1.0, 11=1.1
    int execute_indirect_tier = 0;
    bool sample_cmp_gradient_bias = false;
    bool extended_command_info = false;
    
    // OPTIONS22 (may not be in all SDKs)
    bool shader_execution_reordering = false;
    bool create_byte_offset_views = false;
    uint32_t max_1d_dispatch = 0;
    uint32_t max_1d_dispatch_mesh = 0;
    
    // Architecture
    bool uma = false;
    uint32_t shader_model = 0;
    int resource_binding_tier = 0;
};

D3D12FeatureSupport g_features;

// Forward declaration
struct State;

// Function declarations (defined after State)
void query_d3d12_features(State& s);
void enhanced_barrier(State& s, ID3D12Resource* resource,
                      D3D12_RESOURCE_STATES before, D3D12_RESOURCE_STATES after);
void enhanced_barrier_begin(State& s, ID3D12Resource* resource,
                            D3D12_RESOURCE_STATES before, D3D12_RESOURCE_STATES after,
                            D3D12_RESOURCE_BARRIER* out_barrier);
void enhanced_barrier_end(State& s, D3D12_RESOURCE_BARRIER* barrier);

// ============================================================================
// Constants
// ============================================================================

constexpr std::uint32_t kElemsPerBlock = 32;
constexpr std::uint32_t kRawBlockBytes = 34;
// One warp per row in q8_0_gemv.hlsl, so 8 rows per 256-thread group. The shader
// derives local_row as tid/32, which only lines up if this stays 8.
constexpr std::uint32_t kRowsPerGroup = 8;
// The GEMM shader blocks 8 output rows per workgroup (ROWS_PER_GROUP in the HLSL),
// which is independent of the GEMV shader's row-block size above.
// Must match ROWS_PER_GROUP in q8_0_gemm.hlsl: the shader takes rows-per-workgroup
// as a compile-time constant, so a mismatch here silently under- or over-dispatches.
// One warp owns one output row, so a thread block covers 32 rows.
constexpr std::uint32_t kGemmRowsPerGroup = 32;
constexpr std::uint32_t kTokensPerTile = 32;
// GEMM v2 (q8_0_gemm_v2.hlsl, ZEN_D3D12_GEMM_V2=1): 256-thread groups of
// 8 rows, 16 tokens per tile. Bit-identical math; different tiling only.
constexpr std::uint32_t kGemmRowsPerGroupV2 = 8;
constexpr std::uint32_t kTokensPerTileV2 = 16;
// GEMM v3 (q8_0_gemm_v3.hlsl, ZEN_D3D12_GEMM_V3=1): 1024-thread groups of
// 32 rows, 8 tokens per tile. Same K order as v1 so bit-identical; the
// smaller tile removes the 32-token waste at verify T=4..8. Groups stay
// 32-wide at 1024 threads; only BLOCK_T (and groupshared, 32 KB -> 8 KB) moves.
constexpr std::uint32_t kGemmRowsPerGroupV3 = 32;
constexpr std::uint32_t kTokensPerTileV3 = 8;
// Integer prefill GEMM (q8_0_gemm_i8.hlsl): 128 rows x 128 tokens per workgroup,
// the token tile in two 64-token subtiles so one staged weight block feeds both.
// Must match RM, TM and TS in the shader.
constexpr std::uint32_t kGemmRowsPerGroupI8 = 128;
constexpr std::uint32_t kGemmTokensPerTileI8 = 128;
// fp32 register-tile GEMM (q8_0_gemm_t.hlsl): 64 rows x 64 tokens. Must match the
// shader's TM and the row extent of one workgroup.
constexpr std::uint32_t kGemmRowsPerGroupT = 64;
constexpr std::uint32_t kGemmTokensPerTileT = 64;
// Below this many elements a dispatch costs more than the arithmetic it saves.
constexpr std::size_t kMinElements = 256u * 1024u;
constexpr std::uint64_t kVRAMBudgetPercent = 80;
constexpr double kSpinWaitUs = 2000.0;

struct GemvParams {
    std::uint32_t rows;
    std::uint32_t blocks_per_row;
    std::uint32_t rows_per_group;
    std::uint32_t reserved;
};

// Matches quantize_acts.hlsl QuantParams: {uint blocks; uint columns;}.
struct QuantParams {
    std::uint32_t blocks;
    std::uint32_t columns;
};

// Matches q8_0_gemm_i8_prep.hlsl PrepParams: {uint blocks; uint columns; uint tokens;}.
struct I8PrepParams {
    std::uint32_t blocks;
    std::uint32_t columns;
    std::uint32_t tokens;
    std::uint32_t reserved;
};

struct GemmParams {
    std::uint32_t rows;
    std::uint32_t blocks_per_row;
    std::uint32_t token_count;
    std::uint32_t tokens_per_tile;
};

struct WeightEntry {
    // One resource holds [quants | 256B pad | scales]. Two committed resources per
    // tensor cost ~0.85ms each (every CreateCommittedResource creates its own implicit
    // heap), measured at 191ms of a 476ms staging pass across 112 tensors. scales_va
    // points into this same buffer, so holding `quants` keeps both alive - which is
    // also what preserves the F-09 lifetime guarantee.
    ComPtr<ID3D12Resource> quants;  // 32 bytes per block, 16-byte aligned
    std::uint64_t scales_va{};      // quants GPU VA + scale_offset
    std::size_t rows{};
    std::size_t columns{};
    // 0 = repacked Q8_0, 4/5 = raw Q4_K/Q5_K. Pointer reuse must not
    // cause one shader to interpret another format's resident bytes.
    unsigned kind{};
};

// Concatenated weight table for the pipeline's fused dispatches: one buffer holds
// the part tensors' quant bytes back to back, then all their scale blocks, so a
// single multi-row GEMV covers q|k|v or gate|up. Built by ensure_fused_mat.
struct FusedMat {
    ComPtr<ID3D12Resource> quants{};
    std::uint64_t scales_va{};
    std::size_t rows{};
    std::size_t cols{};
};

// Component tags for the trace table. Each maps to the code path that owns one
// command list (and therefore one fence wait), which is the unit that actually costs.
enum class Comp : int {
    Projections,  // gemv_batch_locked: qkv and attn-out matvec lists
    FfnUpDown,    // gemv_ffn_locked: gate|up + SiLU + down in one list
    FfnFused,     // ffn_residual_fused_locked: 8 dispatches in one list
    Norms,        // rms_norm_locked
    Residual,     // addn_locked
    Count
};

// Timestamp heap layout. One 128-slot heap serves four diagnostic regimes that are
// enabled by different switches, so every consumer names its slots here instead of at the
// call site. Two defects in this file's history came from exactly that: a slot read while
// nothing had stamped it (the stage table started on slot 0, which is emitted only when the
// layer brackets are on, so it was silently skipped past 20 layers) and two regimes
// disagreeing about what a number meant.
//
//   slot(s)     owner                        enabled by
//   0           layer-bracket origin         TRACE, <=20 layers
//   1..2L+1     per-layer brackets, 2/layer  same
//   34..40      decode prologue stamps       OPSTAMPS
//   41..57      layer-0 op stamps            OPSTAMPS  (kOpStampFirst)
//   58..62      barrier / drain straddle     OPSTAMPS
//   70..73      pre-attention bisection      OPSTAMPS  (exploratory, read back)
//   101..111    stage table boundaries       TRACE     (106 unused: gate|up merged)
//   112         stage table origin           TRACE     (kTableStart)
//   124..125    whole decode token           TRACE     (kTokenStart/kTokenEnd)
//
// The stage table never reads 0: it starts at 112, a stamp emitted wherever TRACE is on
// regardless of whether the layer brackets are. That is what decouples the two regimes.
namespace ts {
// Slot 0 is any bracket's origin, not the table's: several lists open their own single
// bracket here, and the stage table deliberately does not read it.
constexpr UINT kBracketOrigin = 0;
constexpr UINT kLayerBracketFirst = 1;
constexpr UINT kOpStampFirst = 41;
constexpr UINT kStageNormQkv = 101;
constexpr UINT kStageQkNorm = 102;
constexpr UINT kStageRope = 103;
constexpr UINT kStageKvAppend = 111;
constexpr UINT kStageFlash = 104;
constexpr UINT kStageFfnPre = 105;
// 106 is the gate|up boundary that the merged dispatch removed; kept unused and named so
// the gap in the table is deliberate rather than a missing stamp.
constexpr UINT kStageGateUpRetired = 106;
constexpr UINT kStageSilu = 107;
constexpr UINT kStageDown = 108;
constexpr UINT kStageAddn = 109;
constexpr UINT kStageFfnAddnEnd = 110;
constexpr UINT kTableStart = 112;
constexpr UINT kTableResolveCount = 113;  // slots 0..112 inclusive
constexpr UINT kTokenStart = 124;
constexpr UINT kTokenEnd = 125;
constexpr UINT kHeapCount = 128;
}  // namespace ts

struct State {
    std::mutex mutex;
    bool ready{};
    bool failed{};
    // HRESULT of the last D3D12CreateDevice attempt, so a failed initialization can
    // name the cause instead of quietly running the whole model on the CPU.
    long device_hr{};
    AdapterInfo adapter{};
    Stats stats{};
    // The adapter as IDXGIAdapter3, which is the only interface that reports the
    // local-memory budget (DXGI 1.4). Held so residency decisions re-read the budget
    // while the process runs instead of trusting the heap size measured once.
    ComPtr<IDXGIAdapter3> adapter3;
    // Tenths of the budget already reported. Starts at 0 so the first print is the 10%
    // crossing: a first tensor rounds to "0 MB (0%)", which reads as nothing uploaded.
    int budget_band{0};

    ComPtr<ID3D12Device> device;
    ComPtr<ID3D12CommandQueue> queue;
    ComPtr<ID3D12CommandAllocator> allocator;
    ComPtr<ID3D12GraphicsCommandList> list;
    ComPtr<ID3D12Fence> fence;
    HANDLE fence_event{};
    std::uint64_t fence_value{};
    ComPtr<ID3D12RootSignature> root;
    ComPtr<ID3D12PipelineState> pso_gemv;
    // DP4A decode path (ZEN_D3D12_DP4A=1): int8-activation GEMV + the activation
    // quantizer that produces its input. Null when the CSO failed to build.
    ComPtr<ID3D12PipelineState> pso_gemv_dp4a;
    ComPtr<ID3D12PipelineState> pso_quantize_acts;
    ComPtr<ID3D12PipelineState> pso_rope;
    // Batched prefill RoPE (ZEN_D3D12_ROPE_PREFILL=1, T >= MIN_T on the host).
    // Optional: init does not fail when this PSO is null; rope_apply_prefill then
    // returns false and the caller stays on the CPU rope path. Decode rope is
    // pso_rope above, untouched.
    ComPtr<ID3D12PipelineState> pso_rope_prefill;
    ComPtr<ID3D12PipelineState> pso_attn;
    // attention2 (2 heads per 64-thread wave64), behind ZEN_D3D12_ATTN2=1.
    // Optional: null when its CSO failed to build, in which case attention.hlsl
    // stays selected regardless of the env gate.
    ComPtr<ID3D12PipelineState> pso_attn2;
    // attention3: decode attention with the KV window split across the waves of a
    // 256-thread workgroup (one workgroup per head). Selected by ZEN_D3D12_ATTN3,
    // default on; null means its CSO failed to build and attention/attention2 stays.
    ComPtr<ID3D12PipelineState> pso_attn3;

    // Device-resident KV cache, [layers][kv_heads][context][head_dim] floats, with k and
    // v in separate buffers. Configured once per model by kv_cache_configure; the
    // attention block appends at `pos` with a device-to-device copy, so k and v never
    // travel to the host.
    // Both caches carry D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS and live in
    // UNORDERED_ACCESS permanently: decode writes the current token's k/v rows straight
    // from compute (rope-k and the v matvec bound at the UAV slots) and attention reads
    // them as UAVs, so no per-layer state transition ever touches these 256MB buffers.
    ComPtr<ID3D12Resource> kcache;
    ComPtr<ID3D12Resource> vcache;
    std::size_t kv_layers{};
    std::size_t kv_context{};
    std::size_t kv_heads{};
    std::size_t kv_head_dim{};
    // The configured shape, packed and published for lock-free reads. The runtime asks
    // "can device attention run?" per layer per token, and answering it through the
    // mutex measured ~1% of decode time in queueing behind GPU submissions. The fields
    // below stay the truth; this word is only a fast, always-current copy: written on a
    // successful configure, cleared before the buffers are replaced and by every reset.
    // 0 means "nothing configured". Each field must fit in 21 bits.
    std::atomic<std::uint64_t> kv_shape{0};

    // Resident-prefix record for kv_cache_prefix_resident: per layer, the contiguous
    // position range [first, first + count) known to be resident in that layer's cache
    // slices. Grown by every successful K/V write this backend performs (appends and
    // decode paths), discarded whenever the cache buffers are (re)created or reset.
    // Under-reports on gappy append patterns by design: claiming a position resident
    // that is not would hand decode a wrong attention window.
    struct KvResidentSpan {
        std::size_t first{};
        std::size_t count{};
        bool valid{};
    };
    std::vector<KvResidentSpan> kv_resident;

    // Small CPU-visible operands for the attention block. Upload heaps mean the host
    // writes them directly, so the block needs no staging copy for q/k/v or the table.
    ComPtr<ID3D12Resource> dq, dk, dv, dqr, dkr, dcos, dsin, datt;
    // Third activation arena for the whole-layer path: the first residual base has to
    // stay readable while another buffer is being written, and two arenas cannot hold
    // it alongside everything else.
    ComPtr<ID3D12Resource> hbuf;
    std::size_t h_cap{};
    // Pipeline path per-layer input staging, on the default heap: every layer
    // copies its input here once (xbuf for layer 0, the previous layer's output
    // otherwise) so rms/addn bindings are uniform across layers and no
    // upload-heap resource is ever used as a copy destination.
    ComPtr<ID3D12Resource> hin;
    std::size_t hin_cap{};
    // Pipeline path norm table: one row per (layer, position-in-layer) at 2*layer
    // and 2*layer+1 offsets. A single shared slot overwritten per layer made
    // every layer execute with the last layer's norm weights.
    ComPtr<ID3D12Resource> nrm;
    void* nrm_cpu{};
    std::size_t nrm_cap{};
    void* dq_cpu{};
    void* dk_cpu{};
    void* dv_cpu{};
    void* dqr_cpu{};
    void* dkr_cpu{};
    void* dcos_cpu{};
    void* dsin_cpu{};
    // One capacity per buffer: sharing a single cap made a smaller buffer look
    // large enough as soon as a bigger sibling had been sized first.
    std::size_t dq_cap{}, dk_cap{}, dv_cap{}, dqr_cap{}, dkr_cap{};
    std::size_t dcos_cap{}, dsin_cap{}, datt_cap{};
    ComPtr<ID3D12PipelineState> pso_gemm;
    ComPtr<ID3D12PipelineState> pso_gemm_q4k;
    ComPtr<ID3D12PipelineState> pso_gemm_q1_0;
    ComPtr<ID3D12PipelineState> pso_gemm_q6_k;
    ComPtr<ID3D12PipelineState> pso_gemm_sh;
    ComPtr<ID3D12PipelineState> pso_gemm_v2;
    ComPtr<ID3D12PipelineState> pso_gemm_v3;
    // Register-tiled prefill GEMM (64x64 tile, 4x4 micro-tile). Optional: null keeps
    // the v1 kernel.
    ComPtr<ID3D12PipelineState> pso_gemm_t;
    ComPtr<ID3D12PipelineState> pso_gemm_rt;
    ComPtr<ID3D12PipelineState> pso_gemm_fused;
    ComPtr<ID3D12PipelineState> pso_gemm_dp4a;
    // Integer-domain prefill GEMM (no dequant, v_dot4_i32_i8). Null when the CSO
    // could not be built (device below Shader Model 6.4); callers fall back.
    ComPtr<ID3D12PipelineState> pso_gemm_i8;
    // Split-K build of the i8 GEMM plus its reduction, opt-in via
    // ZEN_D3D12_GEMM_I8_SPLITK. gemm_partials holds [split][token][row] float tiles.
    ComPtr<ID3D12PipelineState> pso_gemm_i8_split;
    ComPtr<ID3D12PipelineState> pso_gemm_i8_reduce;
    // Prequantised-activation build of the i8 kernel and the pass that feeds it.
    ComPtr<ID3D12PipelineState> pso_gemm_i8_pq;
    ComPtr<ID3D12PipelineState> pso_gemm_i8_prep;
    ComPtr<ID3D12Resource> gemm_partials;
    std::size_t gemm_partials_cap = 0;
    // ZEN_D3D12_GEMM_I8_PREQUANT staging: [int8 activations][fp32 scale per (token, block)].
    ComPtr<ID3D12Resource> gemm_xprep;
    std::size_t gemm_xprep_cap = 0;

    // Per-token activation scales for the DP4A GEMM, one float each.
    ComPtr<ID3D12Resource> gemm_xscale;
    void* gemm_xscale_cpu{};
    std::size_t gemm_xscale_cap{};
    ComPtr<ID3D12PipelineState> pso_silu;
    ComPtr<ID3D12PipelineState> pso_rms;
    // Per-head q/k RMS norm (Qwen3). Optional: null keeps the pipeline closed to those
    // models, exactly like the pre-existing gate did.
    ComPtr<ID3D12PipelineState> pso_qknorm;
    ComPtr<ID3D12PipelineState> pso_addn;
    ComPtr<ID3D12PipelineState> pso_flash_attn;
    // Tiled prefill attention (shaders/flash_attention_tile.hlsl). Optional: a
    // missing CSO or a non-wave64 device keeps the one-wave-per-token kernel.
    ComPtr<ID3D12PipelineState> pso_flash_tile;
    // Keys-across-lanes prefill attention (shaders/flash_attention_keys.hlsl):
    // one lane owns one key. Optional too; see flash_kernel_pick.
    ComPtr<ID3D12PipelineState> pso_flash_keys;
    // Same one-lane-per-key design widened to head_dim 64 by giving each 32-lane block
    // two query heads (shaders/flash_attention_keys64.hlsl). Optional like the rest.
    ComPtr<ID3D12PipelineState> pso_flash_keys64;
    // Producer-fused quantize variants (ZEN_D3D12_DP4A_FUSEQ=1): rms/silu/
    // attention dispatches that also write the qact int8/scale streams (u3/u4).
    // Null when the CSO failed to build; the unfused path is then used.
    ComPtr<ID3D12PipelineState> pso_rms_fuse;
    ComPtr<ID3D12PipelineState> pso_silu_fuse;
    ComPtr<ID3D12PipelineState> pso_attn_fuse;

    // FlashAttention prefill scratch, reused across layers. Reallocating these per
    // call meant four CreateCommittedResource round trips and a fresh 2 MB
    // upload/readback pair for every layer of every prefill, which cost more than
    // the kernel itself. Grown on demand, never shrunk.
    ComPtr<ID3D12Resource> fa_q;      // device Q [tokens, heads, head_dim]
    ComPtr<ID3D12Resource> fa_out;    // device O (UAV)
    void* fa_q_cpu{};                 // mapped Q (UPLOAD heap, read as an SRV)
    ComPtr<ID3D12Resource> fa_rd;     // readback staging for O
    ComPtr<ID3D12Resource> fa_qup;    // ablation: staging for the two-hop upload
    ComPtr<ID3D12Resource> fa_qdev;   // ablation: VRAM SRV for the two-hop upload
    void* fa_qup_cpu{};
    std::size_t fa_cap{};

    // Persistent command allocators/lists for the multi-layer decode pipeline.
    // Creating these inside the per-layer loop cost ~3.7 ms of a 7.9 ms token:
    // CreateCommandAllocator + CreateCommandList are expensive driver calls and
    // must be hoisted out of any hot path and Reset() instead.
    std::vector<ComPtr<ID3D12CommandAllocator>> pipe_allocs;
    std::vector<ComPtr<ID3D12GraphicsCommandList4>> pipe_lists;

    // Async copy queue for KV cache operations (overlaps with compute)
    ComPtr<ID3D12CommandQueue> copy_queue;
    ComPtr<ID3D12CommandAllocator> copy_allocator;
    ComPtr<ID3D12GraphicsCommandList> copy_list;
    ComPtr<ID3D12Fence> copy_fence;
    HANDLE copy_fence_event{};
    std::uint64_t copy_fence_value{};

    ComPtr<ID3D12Resource> params;
    void* params_cpu{};
    ComPtr<ID3D12Resource> xbuf;
    void* x_cpu{};
    std::size_t x_cap{};
    ComPtr<ID3D12Resource> ybuf;
    ComPtr<ID3D12Resource> yread;
    ComPtr<ID3D12Resource> fbuf;
    std::size_t f_cap{};
    // Prefill attention front half (attn_prefill_front_locked): rotated q/k staging
    // plus the per-prefill rope tables and qk-norm rows. The staging buffer is a
    // device heap because rope reads one region as an SRV while writing another as a
    // UAV, so they cannot alias; the tables are upload-heap because they are only ever
    // read through root SRVs.
    ComPtr<ID3D12Resource> front_dev;
    std::size_t front_dev_cap{};
    // Attention RMS-norm output for the fused prefill front: the front stages the
    // residual, so the rows its QKV GEMMs read are normalised in-list.
    ComPtr<ID3D12Resource> attn_norm_dev;
    std::size_t attn_norm_cap = 0;
    std::size_t front_bytes{};  // q+k+v span a device-Q flash may read
    // Result of the finiteness check the fused FFN readback performs inline. The caller
    // used to scan those same 5.2 MB again on the host right after the copy.
    bool prefill_x_finite{true};
    // Residual kept on the device between merged prefill layers: ybuf + prefill_res_off
    // holds the layer output, which the next layer's attention norm and its FFN residual
    // add both read there. `host_valid` says whether the caller's buffer matches it.
    bool prefill_resident{};
    std::uint64_t prefill_res_off{};
    std::size_t prefill_res_tokens{}, prefill_res_hidden{};
    float* prefill_out_host{};
    bool prefill_host_valid{true};
    // ZEN_D3D12_PREFILL_ONE_SUBMIT: consecutive merged prefill layers append to one
    // command list and share one fence instead of paying a Close/submit/wait per
    // layer. Measured per-layer fence latency (submit scope minus stamped GPU time,
    // 16 layers): 125 us at T=64, 168 at T=128, 400 at T=512 - 8-12% of prefill.
    //
    // The list can only be carried when nothing the recorded layers read can be
    // rewritten before they execute, so the per-layer staging that differs between
    // layers gets its own slab:
    //   - parameters: identical for a uniform model (rows/widths/token counts do not
    //     vary by layer), so the shared slot range is reused as-is;
    //   - the front table (attn norm weight, qk-norm rows, rope tables): the norm
    //     weight changes every layer, so it needs kBatchSlabs slabs;
    //   - the residual staging: only layer 0 stages from the host; the chain keeps
    //     later layers on the device.
    // Timestamps are skipped while batching: one query heap slot per stage cannot be
    // read back before the next layer overwrites it, and a per-layer ring would need
    // a 128-slot ring per layer for a diagnostic only the batched wall time needs.
    bool batch_open{};
    std::size_t batch_next_layer{};
    std::size_t batch_tokens{}, batch_hidden{};
    // Slabs handed out in the open list. The ring may not wrap while the list is
    // unexecuted: the layer that would reuse slab 0 writes it at record time, before the
    // layer already recorded against it has read it.
    std::size_t batch_used_layers{};
    // Per-stage GPU time inside the merged prefill submission (TRACE=1 only): the layer
    // bracket said how long a layer took, not where the time went.
    //
    // These cover ONE prefill pass and are reset when a pass stamps its layer 0. They used
    // to be process-lifetime totals: a run that warms up at T=16 and then benchmarks at
    // T=128 accumulated 16 + 48 layers and printed layers=64 for a 16-layer model, with the
    // mean blending two token counts. Multiplying such a mean by the model depth is then
    // off by the number of passes, which is what made the absolute column read ~5x too
    // large against the prefill wall.
    std::uint64_t stage_us[10]{};
    std::uint64_t stage_layers{};
    // The layer's own bracket (stamps 0..1) and the host time it cost, summed over the same
    // pass: the marker deltas must tile the bracket, and the bracket must fit inside the
    // host time, so the table can be reconciled against the wall instead of trusted.
    std::uint64_t stage_bracket_us{};
    std::uint64_t stage_host_us{};
    std::uint32_t stage_tokens{};  // token count of the pass being described
    ComPtr<ID3D12Resource> front_tab;
    void* front_tab_cpu{};
    std::size_t front_tab_cap{};
    // DP4A decode activation-quant staging: [int8 acts (1B/elem) | fp32 scales
    // per 32-elem block], dedicated DEFAULT-heap buffer. It MUST live in a
    // separate resource from fbuf: the DP4A matvec reads the tail as SRV (needs
    // NSR) and writes arena B as UAV in the SAME dispatch - one resource cannot
    // be in two states at once, and SRV reads of UAV-state resources do not work
    // on this runtime. So each site does: quantize (UAV write) -> UAV barrier ->
    // transition UAV -> NSR -> gemv_dp4a (NSR read) -> transition NSR -> UAV
    // (restores the write state for the next site/layer).
    ComPtr<ID3D12Resource> qact;
    std::size_t qact_cap{};
    ComPtr<ID3D12Resource> wbuf;
    void* w_cpu{};
    std::size_t w_cap{};
    // Third upload operand, needed by the fused FFN path: it feeds an activation, a
    // residual base and a norm weight to one command list at the same time.
    ComPtr<ID3D12Resource> nbuf;
    void* n_cpu{};
    std::size_t n_cap{};
    std::size_t y_cap{};
    ComPtr<ID3D12Resource> stage;
    // Buffers replaced by a growing upload/scratch allocation. Freeing them at the
    // replacement is a use-after-free: the queue may still be reading the old copy, and
    // the GPU reports that as a page fault far away from the free (the VA is unmapped and
    // reused by the next small allocation). They are released by the next completed wait.
    std::vector<ComPtr<ID3D12Resource>> retired;
    void* stage_cpu{};
    std::size_t stage_cap{};

    bool trace{};
    // Wave size is <= 64 lanes (see query_d3d12_features): required by the
    // tiled prefill attention kernel.
    bool wave_tile_ok{};
    bool no_readback{};
    ComPtr<ID3D12QueryHeap> ts_heap;
    ComPtr<ID3D12Resource> ts_read;
    std::uint64_t ts_freq{};

    // Three-way host split of one prefill layer submission (ZEN_D3D12_TRACE=1): the
    // cost of recording the list, of handing it to the queue, and of waiting for it to
    // retire. Kept apart so the dominant term names its own fix -- a long record wants
    // fewer root-parameter writes, a long submit wants fewer lists, a long wait wants
    // fewer submissions or faster kernels.
    std::uint64_t last_record_us{};
    std::uint64_t last_submit_us{};
    std::uint64_t last_wait_us{};
    std::uint64_t last_signal_us{};

    // Weight bytes actually recorded into the current submission. The decode bandwidth
    // line used to divide a literal 1.31 GB by the stamped window, which assumed the LM
    // head travels in the same submission as the layers. Counting the bytes the queue was
    // actually given is the only way to check that assumption.
    std::uint64_t sub_bytes{};

    // Per-component trace accumulators (ZEN_D3D12_TRACE=1).
    struct CompStat {
        std::uint64_t ops{};
        std::uint64_t submits{};
        std::uint64_t dev_us{};
        std::uint64_t wait_us{};
    };
    CompStat comp_stats[static_cast<int>(Comp::Count)]{};
    Comp current_comp{Comp::Projections};

    std::unordered_map<const void*, WeightEntry> weights;
    std::map<const std::uint8_t*, FusedMat> fused_mats;
    std::uint64_t weight_bytes{};
    std::uint64_t residency_generation{};

};

void clear_residency(State& s) {
    s.weights.clear();
    s.fused_mats.clear();
    s.weight_bytes = 0;
    s.stats.weight_bytes = 0;
    s.budget_band = 0;
    ++s.residency_generation;
}

void release_fused_mat(State& s, const std::uint8_t* key) {
    const auto it = s.fused_mats.find(key);
    if (it == s.fused_mats.end()) return;
    const std::uint64_t bytes = it->second.quants ? it->second.quants->GetDesc().Width : 0;
    if (s.trace) {
        std::printf("[d3d12] free va=0x%llx bytes=%llu (fused weights)\n",
                    static_cast<unsigned long long>(it->second.quants
                        ? it->second.quants->GetGPUVirtualAddress() : 0),
                    static_cast<unsigned long long>(bytes));
        std::fflush(stdout);
    }
    s.weight_bytes = s.weight_bytes >= bytes ? s.weight_bytes - bytes : 0;
    s.fused_mats.erase(it);
    s.stats.weight_bytes = s.weight_bytes;
}

// ============================================================================
// D3D12 Feature Support Detection Implementation
// ============================================================================

// Maps legacy D3D12_RESOURCE_STATES to new BARRIER_LAYOUT
D3D12_BARRIER_LAYOUT state_to_layout(D3D12_RESOURCE_STATES state) {
    // Simplified mapping for compute-only resources
    if (state & D3D12_RESOURCE_STATE_UNORDERED_ACCESS) return D3D12_BARRIER_LAYOUT_UNORDERED_ACCESS;
    if (state & D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE) return D3D12_BARRIER_LAYOUT_SHADER_RESOURCE;
    if (state & D3D12_RESOURCE_STATE_COPY_DEST) return D3D12_BARRIER_LAYOUT_COPY_DEST;
    if (state & D3D12_RESOURCE_STATE_COPY_SOURCE) return D3D12_BARRIER_LAYOUT_COPY_SOURCE;
    if (state & D3D12_RESOURCE_STATE_COMMON) return D3D12_BARRIER_LAYOUT_COMMON;
    if (state & D3D12_RESOURCE_STATE_GENERIC_READ) return D3D12_BARRIER_LAYOUT_GENERIC_READ;
    return D3D12_BARRIER_LAYOUT_COMMON;
}

D3D12_BARRIER_SYNC state_to_sync(D3D12_RESOURCE_STATES state) {
    if (state & D3D12_RESOURCE_STATE_UNORDERED_ACCESS) return D3D12_BARRIER_SYNC_COMPUTE_SHADING;
    if (state & D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE) return D3D12_BARRIER_SYNC_COMPUTE_SHADING;
    if (state & D3D12_RESOURCE_STATE_COPY_DEST) return D3D12_BARRIER_SYNC_COPY;
    if (state & D3D12_RESOURCE_STATE_COPY_SOURCE) return D3D12_BARRIER_SYNC_COPY;
    return D3D12_BARRIER_SYNC_NONE;
}

// Large host-side copies for the attention round trip. Q up and att down are
// 8 MiB each per layer (512 tokens, 32 heads, head_dim 128), and one core
// sustains ~16 GB/s, so the copy is spread over the compute pool. Capped at 4
// workers on purpose: pooled threads are asleep by the time a prefill layer
// reaches this point, and each wake costs ~30 us, so beyond four the wake price
// exceeds the bandwidth it buys. Below 2 MiB the pool is all overhead.
void copy_parallel(void* dst, const void* src, std::size_t bytes) {
    constexpr std::size_t kChunk = std::size_t(1) << 20;
    static const unsigned workers = [] {
        zen::ResourceGovernor governor;
        return std::min(4u, std::max(1u, governor.current_policy().worker_threads));
    }();
    if (bytes < 2 * kChunk || workers <= 1) {
        std::memcpy(dst, src, bytes);
        return;
    }
    const std::size_t chunks = (bytes + kChunk - 1) / kChunk;
    auto* d = static_cast<std::uint8_t*>(dst);
    const auto* s = static_cast<const std::uint8_t*>(src);
    zen::ComputePool::instance().parallel_for(chunks, workers,
                                              [&](std::size_t first, std::size_t last) {
        for (std::size_t c = first; c < last; ++c) {
            const std::size_t off = c * kChunk;
            const std::size_t n = std::min(kChunk, bytes - off);
            std::memcpy(d + off, s + off, n);
        }
    });
}

void query_d3d12_features(State& s) {
    // Wave size. The tiled prefill attention kernel puts one key per lane and
    // sizes its key tile from WaveGetLaneCount(), so it needs the wave to be no
    // wider than 64 lanes (its groupshared probability row and its FAQD=4
    // dimension split are both sized for <= 64). RDNA reports Min=32, Max=64
    // because both widths are legal, so the test is on Max alone. A device that
    // reports nothing keeps the legacy kernel.
    D3D12_FEATURE_DATA_D3D12_OPTIONS1 opts1{};
    s.wave_tile_ok = SUCCEEDED(s.device->CheckFeatureSupport(D3D12_FEATURE_D3D12_OPTIONS1,
                                                             &opts1, sizeof(opts1))) &&
                     opts1.WaveLaneCountMin >= 32 && opts1.WaveLaneCountMax <= 64;

    // OPTIONS12
    D3D12_FEATURE_DATA_D3D12_OPTIONS12 opts12{};
    if (SUCCEEDED(s.device->CheckFeatureSupport(D3D12_FEATURE_D3D12_OPTIONS12, &opts12, sizeof(opts12)))) {
        g_features.enhanced_barriers = opts12.EnhancedBarriersSupported;
        g_features.relaxed_format_casting = opts12.RelaxedFormatCastingSupported;
    }
    
    // OPTIONS13
    D3D12_FEATURE_DATA_D3D12_OPTIONS13 opts13{};
    if (SUCCEEDED(s.device->CheckFeatureSupport(D3D12_FEATURE_D3D12_OPTIONS13, &opts13, sizeof(opts13)))) {
        g_features.unrestricted_buffer_texture_copy = opts13.UnrestrictedBufferTextureCopyPitchSupported;
        g_features.unrestricted_vertex_alignment = opts13.UnrestrictedVertexElementAlignmentSupported;
    }
    
    // OPTIONS14
    D3D12_FEATURE_DATA_D3D12_OPTIONS14 opts14{};
    if (SUCCEEDED(s.device->CheckFeatureSupport(D3D12_FEATURE_D3D12_OPTIONS14, &opts14, sizeof(opts14)))) {
        g_features.advanced_texture_ops = opts14.AdvancedTextureOpsSupported;
        g_features.writeable_msaa = opts14.WriteableMSAATexturesSupported;
    }
    
    // OPTIONS15
    D3D12_FEATURE_DATA_D3D12_OPTIONS15 opts15{};
    if (SUCCEEDED(s.device->CheckFeatureSupport(D3D12_FEATURE_D3D12_OPTIONS15, &opts15, sizeof(opts15)))) {
        g_features.triangle_fan = opts15.TriangleFanSupported;
        g_features.dynamic_index_buffer_strip = opts15.DynamicIndexBufferStripCutSupported;
    }
    
    // OPTIONS16
    D3D12_FEATURE_DATA_D3D12_OPTIONS16 opts16{};
    if (SUCCEEDED(s.device->CheckFeatureSupport(D3D12_FEATURE_D3D12_OPTIONS16, &opts16, sizeof(opts16)))) {
        g_features.dynamic_depth_bias = opts16.DynamicDepthBiasSupported;
        g_features.gpu_upload_heap = opts16.GPUUploadHeapSupported;
    }
    
    // OPTIONS17
    D3D12_FEATURE_DATA_D3D12_OPTIONS17 opts17{};
    if (SUCCEEDED(s.device->CheckFeatureSupport(D3D12_FEATURE_D3D12_OPTIONS17, &opts17, sizeof(opts17)))) {
        g_features.non_normalized_samplers = opts17.NonNormalizedCoordinateSamplersSupported;
        g_features.manual_write_tracking = opts17.ManualWriteTrackingResourceSupported;
    }
    
    // OPTIONS18
    D3D12_FEATURE_DATA_D3D12_OPTIONS18 opts18{};
    if (SUCCEEDED(s.device->CheckFeatureSupport(D3D12_FEATURE_D3D12_OPTIONS18, &opts18, sizeof(opts18)))) {
        g_features.render_passes_valid = opts18.RenderPassesValid;
    }
    
    // OPTIONS19
    D3D12_FEATURE_DATA_D3D12_OPTIONS19 opts19{};
    if (SUCCEEDED(s.device->CheckFeatureSupport(D3D12_FEATURE_D3D12_OPTIONS19, &opts19, sizeof(opts19)))) {
        g_features.mismatching_output_dims = opts19.MismatchingOutputDimensionsSupported;
        g_features.compute_only_custom_heap = opts19.ComputeOnlyCustomHeapSupported;
    }
    
    // OPTIONS21
    D3D12_FEATURE_DATA_D3D12_OPTIONS21 opts21{};
    if (SUCCEEDED(s.device->CheckFeatureSupport(D3D12_FEATURE_D3D12_OPTIONS21, &opts21, sizeof(opts21)))) {
        g_features.execute_indirect_tier = static_cast<int>(opts21.ExecuteIndirectTier);
        g_features.sample_cmp_gradient_bias = opts21.SampleCmpGradientAndBiasSupported;
        g_features.extended_command_info = opts21.ExtendedCommandInfoSupported;
    }
    
    // OPTIONS22 (may not be in all SDKs - guard with macro check)
#if defined(D3D12_FEATURE_D3D12_OPTIONS22) && defined(D3D12_FEATURE_DATA_D3D12_OPTIONS22)
    D3D12_FEATURE_DATA_D3D12_OPTIONS22 opts22{};
    if (SUCCEEDED(s.device->CheckFeatureSupport(D3D12_FEATURE_D3D12_OPTIONS22, &opts22, sizeof(opts22)))) {
        g_features.shader_execution_reordering = opts22.ShaderExecutionReorderingActuallyReorders;
        g_features.create_byte_offset_views = opts22.CreateByteOffsetViewsSupported;
        g_features.max_1d_dispatch = opts22.Max1DDispatchSize;
        g_features.max_1d_dispatch_mesh = opts22.Max1DDispatchMeshSize;
    }
#endif
    
    // Architecture
    D3D12_FEATURE_DATA_ARCHITECTURE arch{};
    if (SUCCEEDED(s.device->CheckFeatureSupport(D3D12_FEATURE_ARCHITECTURE, &arch, sizeof(arch)))) {
        g_features.uma = arch.UMA;
    }
    
    D3D12_FEATURE_DATA_SHADER_MODEL sm{};
    sm.HighestShaderModel = D3D_SHADER_MODEL_6_8;
    if (SUCCEEDED(s.device->CheckFeatureSupport(D3D12_FEATURE_SHADER_MODEL, &sm, sizeof(sm)))) {
        g_features.shader_model = static_cast<uint32_t>(sm.HighestShaderModel & 0xF);
    }
    
    D3D12_FEATURE_DATA_D3D12_OPTIONS opts{};
    if (SUCCEEDED(s.device->CheckFeatureSupport(D3D12_FEATURE_D3D12_OPTIONS, &opts, sizeof(opts)))) {
        g_features.resource_binding_tier = static_cast<int>(opts.ResourceBindingTier);
    }
    
    // Update adapter info with new features
    s.adapter.gpu_upload_heap_supported = g_features.gpu_upload_heap;
    
    // Log features
    if (const char* trace = std::getenv("ZEN_D3D12_TRACE"); trace && trace[0] == '1') {
        std::printf("[d3d12] EnhancedBarriers=%d GPUUploadHeap=%d "
                    "ShaderReordering=%d ExecuteIndirectTier=%d ComputeOnlyHeap=%d\n",
                    g_features.enhanced_barriers, g_features.gpu_upload_heap,
                    g_features.shader_execution_reordering,
                    g_features.execute_indirect_tier, g_features.compute_only_custom_heap);
    }
}

// ============================================================================
// Enhanced Barriers Emulation using Legacy D3D12_RESOURCE_BARRIER
// True Enhanced Barriers API (D3D12_BARRIER, D3D12_BUFFER_BARRIER, ID3D12Device10::Barrier)
// requires Agility SDK 1.8+ and Windows 11, which is not available in SDK 1.722.
// This implementation uses legacy D3D12_RESOURCE_BARRIER with BEGIN_ONLY/END_ONLY flags
// to emulate split barriers for overlapping transitions.
// ============================================================================

// Split barrier: begin transition early, end late (legacy D3D12_RESOURCE_BARRIER with BEGIN_ONLY/END_ONLY flags)
void enhanced_barrier_begin(State& s, ID3D12Resource* resource,
                            D3D12_RESOURCE_STATES before, D3D12_RESOURCE_STATES after,
                            D3D12_RESOURCE_BARRIER* out_barrier) {
    out_barrier->Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
    out_barrier->Flags = D3D12_RESOURCE_BARRIER_FLAG_BEGIN_ONLY;
    out_barrier->Transition.pResource = resource;
    out_barrier->Transition.Subresource = D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES;
    out_barrier->Transition.StateBefore = before;
    out_barrier->Transition.StateAfter = after;
}

void enhanced_barrier_end(State& s, D3D12_RESOURCE_BARRIER* barrier) {
    if (!barrier->Transition.pResource) return;
    
    barrier->Flags = D3D12_RESOURCE_BARRIER_FLAG_END_ONLY;
    s.list->ResourceBarrier(1, barrier);
    
    barrier->Transition.pResource = nullptr;  // Mark as consumed
}

// Records one transition barrier into a specific command list. The copy-queue
// paths reset s.copy_list, so they must not reuse the s.list-only wrapper:
// barriers recorded into a closed list are silently dropped by the runtime,
// which leaves the copy queue writing a shader-resource and is exactly the kind
// of illegal state that ends in a removed device.
void transition_on(ID3D12GraphicsCommandList* list, ID3D12Resource* resource,
                   D3D12_RESOURCE_STATES before, D3D12_RESOURCE_STATES after) {
    D3D12_RESOURCE_BARRIER barrier{};
    barrier.Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
    barrier.Flags = D3D12_RESOURCE_BARRIER_FLAG_NONE;
    barrier.Transition.pResource = resource;
    barrier.Transition.Subresource = D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES;
    barrier.Transition.StateBefore = before;
    barrier.Transition.StateAfter = after;
    list->ResourceBarrier(1, &barrier);
}

// Legacy wrapper for transition() function
void transition(State& s, ID3D12Resource* resource, D3D12_RESOURCE_STATES before,
                D3D12_RESOURCE_STATES after) {
    transition_on(s.list.Get(), resource, before, after);
}

// UAV barrier: every unordered-access command recorded before it on `resource`
// (nullptr = every UAV) completes before any UAV access recorded after it. This is
// what orders the compute-written KV cache rows (rope-k / v matvec) with the attention
// dispatch that reads them, without paying a full state transition on the 256MB cache
// buffers. Unlike a transition, a UAV barrier moves no resource state.
void uav_barrier_on(ID3D12GraphicsCommandList* list, ID3D12Resource* resource) {
    D3D12_RESOURCE_BARRIER barrier{};
    barrier.Type = D3D12_RESOURCE_BARRIER_TYPE_UAV;
    barrier.UAV.pResource = resource;
    list->ResourceBarrier(1, &barrier);
}

void uav_barrier(State& s, ID3D12Resource* resource) {
    uav_barrier_on(s.list.Get(), resource);
}

bool all_finite_rows(const float* p, std::size_t n) {
#if defined(ZEN_HAS_AVX2_KERNELS)
    if (zen::cpu_has_avx2_fma() && n >= 8) return zen::all_finite_f32_avx2(p, n);
#endif
    for (std::size_t i = 0; i < n; ++i) {
        std::uint32_t bits = 0;
        std::memcpy(&bits, p + i, sizeof(bits));
        if ((bits & 0x7f800000u) == 0x7f800000u) return false;  // inf or nan
    }
    return true;
}

// Copies host-visible rows into the caller's buffer and rejects non-finite values on the
// way. A separate full scan of the same bytes cost ~0.23 ms/layer at T=512 on top of the
// readback copy that always ran right before it; walking them in L2-sized chunks lets the
// predicate ride on data that is already hot instead of re-reading 5.2 MB from scratch.
bool copy_check_finite(const float* src, float* dst, std::size_t bytes) {
    constexpr std::size_t kChunkBytes = 256u * 1024u;
    const auto* src_bytes = reinterpret_cast<const std::uint8_t*>(src);
    auto* dst_bytes = reinterpret_cast<std::uint8_t*>(dst);
    std::size_t done = 0;
    bool ok = true;
    while (done < bytes) {
        const std::size_t run = (bytes - done) < kChunkBytes ? (bytes - done) : kChunkBytes;
        std::memcpy(dst_bytes + done, src_bytes + done, run);
        if (ok) {
            ok = all_finite_rows(reinterpret_cast<const float*>(dst_bytes + done),
                                 run / sizeof(float));
        }
        done += run;
    }
    return ok;
}

// KV direct-write switch (default ON): rope-k and the v matvec write the current
// token's cache rows straight from compute and attention reads the caches as UAVs.
// ZEN_D3D12_KVDIRECT=0 restores the CopyBufferRegion append path.
bool kv_direct_enabled() {
    const char* e = std::getenv("ZEN_D3D12_KVDIRECT");
    return !(e && e[0] == '0');
}

// Fused LM-head switch (default ON): layer_decode_pipeline also records the final
// rmsnorm, the vocab GEMV and the logits readback into its single command list.
// ZEN_D3D12_LMFUSE=0 makes the backend ignore a passed LmHeadFuse so the caller
// computes the head itself as before.
bool lm_fuse_enabled() {
    const char* e = std::getenv("ZEN_D3D12_LMFUSE");
    return !(e && e[0] == '0');
}

// DP4A decode switch: ZEN_D3D12_DP4A=1 quantises decode GEMV activations to
// int8-activation DP4A. Default OFF: the fp32 path is the parity default.
bool dp4a_enabled() {
    const char* e = std::getenv("ZEN_D3D12_DP4A");
    return e && e[0] == '1';
}

// Register-tiled prefill GEMM switch (default ON): ZEN_D3D12_GEMM_T=0 restores the
// v1 kernel. Selected only when DP4A is off; a null PSO (shader missing) also falls
// back to v1, so init never fails on this switch.
bool gemm_t_enabled() {
    const char* e = std::getenv("ZEN_D3D12_GEMM_T");
    return !(e && e[0] == '0');
}

// Integer-domain GEMM switch: ZEN_D3D12_GEMM_I8=0 opts out of the no-dequant
// kernel for prefill. Default ON: measured 276 -> 2,404 tok/s on Qwen3-4B
// prefill T=512. Transformer prefill is highly resilient to the 1.6e-3
// relative int8 quant error (softmax normalises outliers). zen_d3d12_gemm_parity
// gates the kernel against its own int8-activation reference (1e-4 relative) and
// still checks the fp32 reference, so the accuracy cost stays measured.
bool gemm_i8_enabled() {
    const char* e = std::getenv("ZEN_D3D12_GEMM_I8");
    return !(e && e[0] == '0');
}

// Scale-hoist GEMM switch: ZEN_D3D12_GEMM_SCALEHOIST=1 selects the scale-hoisted
// Q8_0 GEMM (scale multiplied once per block, mad() accumulation). Default OFF.
bool gemm_sh_enabled() {
    const char* e = std::getenv("ZEN_D3D12_GEMM_SCALEHOIST");
    return e && e[0] == '1';
}

// Producer-fused quantize switch: ZEN_D3D12_DP4A_FUSEQ=1 makes the DP4A
// producer dispatches (rms1, attention, rms2, silu) write the qact int8/scale
// streams themselves, skipping the 4 standalone quantize_acts dispatches per
// layer (64/token). Requires ZEN_D3D12_DP4A=1; without it the flag is ignored
// and the fp32 parity default is unchanged. Default OFF: unfused DP4A only.
bool dp4a_fuseq_enabled() {
    const char* e = std::getenv("ZEN_D3D12_DP4A_FUSEQ");
    return e && e[0] == '1';
}

// GEMM v2 switch (prefill): ZEN_D3D12_GEMM_V2=1 selects the 256-thread-group
// tiling (q8_0_gemm_v2). Bit-identical math; v1 stays default until validated.
bool gemm_v2_enabled() {
    const char* e = std::getenv("ZEN_D3D12_GEMM_V2");
    return e && e[0] == '1';
}

// GEMM v3 switch: 8-token-tile kernel, bit-identical math. Default ON
// (ZEN_D3D12_GEMM_V3=0 opts out to v1); measured +6% prefill on Qwen3-4B.
// Takes precedence over v2; DP4A still outranks both (different arithmetic).
bool gemm_v3_enabled() {
    const char* e = std::getenv("ZEN_D3D12_GEMM_V3");
    return !(e && e[0] == '0');
}

bool gemm_rt_enabled() {
    const char* e = std::getenv("ZEN_D3D12_GEMM_RT");
    return e && e[0] == '1';
}

// Prequantised-activation i8 GEMM: ZEN_D3D12_GEMM_I8_PREQUANT=1 has one pass derive the
// per-(token, 32-column) int8 activation blocks and scales, which the i8 kernel then
// reads instead of re-loading and re-quantising the fp32 slab in every row tile
// (16.8 MB -> 4.2 MB at T=512 for ffn-down). The prep pass mirrors the kernel's
// arithmetic, so the bits are unchanged; zen_d3d12_gemm_parity and the cross-build
// fingerprints gate that. Default OFF: the inline-quantise kernel stays the default.
bool gemm_i8_prequant_enabled() {
    const char* e = std::getenv("ZEN_D3D12_GEMM_I8_PREQUANT");
    return e && e[0] == '1';
}
bool gemm_fused_enabled() {
    const char* e = std::getenv("ZEN_D3D12_GEMM_FUSED");
    return e && e[0] == '1';
}

// attention2 switch (2 heads per 64-thread wave64): ZEN_D3D12_ATTN2=1 selects
// shaders/attention2.hlsl; 0 or unset is the default (attention.hlsl). Bit-
// identical math, so the gate is a pure perf switch, never a numeric one.
bool attn2_enabled() {
    const char* e = std::getenv("ZEN_D3D12_ATTN2");
    return e && e[0] == '1';
}

// Optional context gate for attention2: ZEN_D3D12_ATTN2_MINPOS=N engages the
// 2-head kernel only at pos >= N (0 = any position). Exists so a short-context
// regression, if any, can be excluded without a rebuild.
std::size_t attn2_min_pos() {
    const char* e = std::getenv("ZEN_D3D12_ATTN2_MINPOS");
    if (!e || e[0] == '\0') return 0;
    try { return static_cast<std::size_t>(std::stoul(e)); } catch (...) { return 0; }
}

// True when attention2 should run for this decode position: env gate on, PSO
// built, and the context gate met. Single place for the kill switch.
bool use_attn2(State& s, std::size_t pos) {
    return attn2_enabled() && s.pso_attn2 != nullptr && pos >= attn2_min_pos();
}

// attention3 (KV window split across waves, one workgroup per head) is the default
// decode kernel: ZEN_D3D12_ATTN3=0 is the kill switch back to attention/attention2.
// Only the CSO failing to build disables it otherwise, and attention.hlsl then runs.
bool use_attn3(State& s) {
    const char* e = std::getenv("ZEN_D3D12_ATTN3");
    const bool enabled = !(e && e[0] == '0');
    // The kernel holds one head_dim element per lane per round over four rounds, so
    // head_dim > 128 is out of contract (same bound attention.hlsl documents).
    return enabled && s.pso_attn3 != nullptr && s.kv_head_dim <= 128;
}

// Forward declaration
bool wait_gpu(State& s);
// Forward declaration
bool wait_gpu(State& s);

// ============================================================================
// Work Graph Implementation
// ============================================================================

bool build_work_graph(State& s) {
    if (g_features.work_graphs_tier < 10) {
        return false;
    }
    return false;
}

State& state() {
    static State s;
    return s;
}

// The GEMM shader re-reads the activation tile from global memory once per output
// row instead of staging it through groupshared. Parity tests pass at <=1.9e-07
// relative error across all shapes. Enabled by default for prefill.
bool gemm_opted_in() {
    static const bool value = [] {
        const char* flag = std::getenv("ZEN_D3D12_GEMM_EXPERIMENTAL");
        // Default to enabled; allow opt-out with ZEN_D3D12_GEMM_EXPERIMENTAL=0
        if (flag) return flag[0] != '0';
        return true;
    }();
    return value;
}

bool opted_in() {
    static const bool value = [] {
        // DirectX workload runs on GPU only by default when a 12.1 device
        // opens (init fails → CPU fallback, so headless machines stay CPU).
        // Opt out with ZEN_BACKEND=cpu|none or ZEN_D3D12=0.
        const char* backend = std::getenv("ZEN_BACKEND");
        if (backend) {
            std::string name(backend);
            for (char& c : name) {
                c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
            }
            if (name == "cpu" || name == "none") {
                return false;
            }
            if (name == "d3d12" || name == "dx12" || name == "gpu") {
                return true;
            }
        }
        const char* flag = std::getenv("ZEN_D3D12");
        if (flag && flag[0] == '0') {
            return false;
        }
        return true;
    }();
    return value;
}

// When the adapter reports CPU-visible VRAM (i.e. Resizable BAR is live), small
// buffers that the CPU rewrites every dispatch can live in VRAM instead of system
// memory, so the GPU reads them locally instead of crossing PCIe.
//
// A GPU upload heap resource must be created in COMMON and is permanently readable,
// so it never takes a transition barrier; it is still CPU-mappable, so Map() and the
// existing write paths are unchanged. The only new requirement is that a CPU write
// must not race the GPU still reading the previous contents, which holds here because
// every submit path fences with wait_gpu() before the next CPU write.
bool g_gpu_upload_heap = false;

D3D12_HEAP_TYPE upload_heap_type() {
    return g_gpu_upload_heap ? D3D12_HEAP_TYPE_GPU_UPLOAD : D3D12_HEAP_TYPE_UPLOAD;
}

D3D12_RESOURCE_STATES upload_heap_state() {
    return g_gpu_upload_heap ? D3D12_RESOURCE_STATE_COMMON : D3D12_RESOURCE_STATE_GENERIC_READ;
}

// --- Local-memory budget ------------------------------------------------------------
// dedicated_vram is the size of the heap and says nothing about how much of it this
// process may commit right now. DXGI lowers the local budget whenever another
// application, the desktop compositor or a driver reservation holds memory on the same
// adapter, so a model admitted against the heap size alone can land in VRAM that has
// already been promised elsewhere. The driver answers by demoting or paging those
// buffers mid-token: slower than never uploading them, and invisible in the results
// because the work still completes.
//
// Both residency decisions therefore take the smaller of the heap fraction this backend
// has always used and DXGI's live local budget. The query runs on demand rather than
// behind a refresh interval: it is a few microseconds against a load that spends 325 ms
// uploading 1.3 GB, and "what may we commit right now" is only useful fresh.
// Test knobs for the budget. On a large card the model never reaches the eviction path,
// so the CLEAR branches and ensure_fused_mat's budget decline would stay unexecuted:
//   ZEN_D3D12_RESIDENCY_BUDGET_MB=<n>   pin the budget to an absolute size (decimals
//                                       allowed: a fused table is a fraction of a MB)
//   ZEN_D3D12_RESIDENCY_PERCENT=<0.01-100> scale the heap/live budget (default 80);
//                                          fractional percentages are supported for tests
// A malformed or out-of-range value is ignored rather than clamped: a budget of zero
// would refuse every upload and read as a device fault instead of a test setting.
std::uint64_t residency_budget_override() {
    static const std::uint64_t fixed = [] {
        const char* e = std::getenv("ZEN_D3D12_RESIDENCY_BUDGET_MB");
        if (!e || !e[0]) return std::uint64_t(0);
        char* end = nullptr;
        const double mb = std::strtod(e, &end);
        if (end == e || (end && *end) || !(mb > 0.0)) return std::uint64_t(0);
        const double bytes = mb * 1048576.0;
        if (bytes >= double(std::numeric_limits<std::uint64_t>::max())) return std::uint64_t(0);
        return static_cast<std::uint64_t>(bytes);
    }();
    return fixed;
}

std::uint32_t residency_budget_percent_basis_points() {
    // Basis points preserve fractional percentages while keeping the budget
    // calculation in integer arithmetic: 0.1% == 10 basis points.
    static const std::uint32_t basis_points = [] {
        const char* e = std::getenv("ZEN_D3D12_RESIDENCY_PERCENT");
        if (!e || !e[0]) return static_cast<std::uint32_t>(kVRAMBudgetPercent * 100);
        char* end = nullptr;
        const double percent = std::strtod(e, &end);
        if (end == e || (end && *end) || !(percent >= 0.01) || percent > 100.0)
            return static_cast<std::uint32_t>(kVRAMBudgetPercent * 100);
        return static_cast<std::uint32_t>(percent * 100.0 + 0.5);
    }();
    return basis_points;
}

// Overflow-safe admission check shared by per-tensor, K-quant and fused residency.
// A single allocation larger than the whole budget is never made admissible by clearing
// the current map; reject it before evicting anything.
bool residency_would_exceed(std::uint64_t resident, std::uint64_t incoming,
                            std::uint64_t budget) noexcept {
    return incoming > budget || resident > budget - incoming;
}

std::uint64_t residency_budget(State& s) {
    if (s.adapter3) {
        DXGI_QUERY_VIDEO_MEMORY_INFO info{};
        if (SUCCEEDED(s.adapter3->QueryVideoMemoryInfo(0, DXGI_MEMORY_SEGMENT_GROUP_LOCAL, &info))) {
            s.adapter.local_budget = info.Budget;
            s.adapter.local_usage = info.CurrentUsage;
        }
    }
    // Query first even under an override, so the adapter line still reports what the
    // driver says; the override only decides the number residency is measured against.
    if (const std::uint64_t fixed = residency_budget_override()) return fixed;
    const std::uint64_t basis_points = residency_budget_percent_basis_points();
    const std::uint64_t heap = s.adapter.dedicated_vram
        ? s.adapter.dedicated_vram / 10000 * basis_points : 0;
    const std::uint64_t live = s.adapter.local_budget
        ? s.adapter.local_budget / 10000 * basis_points : 0;
    if (!heap) return live;
    if (!live) return heap;
    return std::min(heap, live);
}

// Reports the model's share of the budget once per tenth crossed, starting at the first
// tenth. Only under ZEN_D3D12_TRACE=1: the init line is the one unconditional summary,
// and this is growth detail that would otherwise appear in every test run and server
// start. A print per weight tensor would be ~110 lines per load for Q8_0
// Llama-3.2-1B; tenths keep it to a handful. An eviction or a release resets the band,
// which bounds a thrashing load at ten lines per cycle rather than one per tensor.
void note_residency(State& s) {
    if (!s.trace) return;
    const std::uint64_t budget = residency_budget(s);
    if (!budget) return;
    const int band = static_cast<int>((s.weight_bytes * 10) / budget);
    if (band == s.budget_band) return;
    s.budget_band = band;
    ++s.stats.residency_band_reports;
    std::printf("[d3d12] vram model=%llu MB = %llu%% of the %llu MB residency budget\n",
                static_cast<unsigned long long>(s.weight_bytes >> 20),
                static_cast<unsigned long long>((s.weight_bytes * 100) / budget),
                static_cast<unsigned long long>(budget >> 20));
    std::fflush(stdout);
}

// Names the DRED breadcrumb operations, so the faulting dispatch is identified
// instead of inferred. Only the ops this backend records are spelled out; the
// rest fall back to the numeric enum so nothing is silently mislabelled.
const char* breadcrumb_op_name(D3D12_AUTO_BREADCRUMB_OP op) {
    switch (op) {
        case D3D12_AUTO_BREADCRUMB_OP_DISPATCH: return "Dispatch";
        case D3D12_AUTO_BREADCRUMB_OP_COPYBUFFERREGION: return "CopyBufferRegion";
        case D3D12_AUTO_BREADCRUMB_OP_COPYRESOURCE: return "CopyResource";
        case D3D12_AUTO_BREADCRUMB_OP_RESOURCEBARRIER: return "ResourceBarrier";
        case D3D12_AUTO_BREADCRUMB_OP_EXECUTEBUNDLE: return "ExecuteBundle";
        case D3D12_AUTO_BREADCRUMB_OP_EXECUTEINDIRECT: return "ExecuteIndirect";
        case D3D12_AUTO_BREADCRUMB_OP_CLEARUNORDEREDACCESSVIEW: return "ClearUnorderedAccessView";
        case D3D12_AUTO_BREADCRUMB_OP_RESOLVEQUERYDATA: return "ResolveQueryData";
        case D3D12_AUTO_BREADCRUMB_OP_SETMARKER: return "SetMarker";
        case D3D12_AUTO_BREADCRUMB_OP_BEGINEVENT: return "BeginEvent";
        case D3D12_AUTO_BREADCRUMB_OP_ENDEVENT: return "EndEvent";
        default: return "Other";
    }
}

// The page-fault address reported by DRED, recorded by report_device_removed and
// consumed by dump_live_ranges.
static std::uint64_t g_fault_va{};

// Device-removal forensics.
//
// Once the device is removed every later CreateCommittedResource fails with
// DXGI_ERROR_DEVICE_REMOVED, so the call that reports the error is never the one
// that caused it. GetDeviceRemovedReason() distinguishes a hang (TDR: the GPU ran
// past the 2 s watchdog) from a fault (bad address / illegal state), and DRED adds
// the faulting VA plus the last completed command-list operation. Printing this at
// the first observation point is what turns "allocation failed" into a root cause.
void report_device_removed(ID3D12Device* device, const char* where) {
    if (!device) {
        return;
    }
    const HRESULT reason = device->GetDeviceRemovedReason();
    if (SUCCEEDED(reason)) {
        return;
    }
    // Every later API call fails with the same reason, so report only the first
    // observation; otherwise one removed device produces tens of thousands of
    // identical lines and buries the real signal.
    static bool reported = false;
    if (reported) {
        return;
    }
    reported = true;
    std::fprintf(stderr, "[d3d12] DEVICE REMOVED (first observed at %s) reason=0x%08x\n",
                 where, static_cast<unsigned>(reason));
    switch (reason) {
        case DXGI_ERROR_DEVICE_HUNG:
            std::fprintf(stderr, "[d3d12]   -> DEVICE_HUNG: a dispatch exceeded the TDR watchdog\n");
            break;
        case DXGI_ERROR_DEVICE_RESET:
            std::fprintf(stderr, "[d3d12]   -> DEVICE_RESET\n");
            break;
        case DXGI_ERROR_DRIVER_INTERNAL_ERROR:
            std::fprintf(stderr, "[d3d12]   -> DRIVER_INTERNAL_ERROR\n");
            break;
        case DXGI_ERROR_INVALID_CALL:
            std::fprintf(stderr, "[d3d12]   -> INVALID_CALL (bad API usage, not a GPU fault)\n");
            break;
        default:
            std::fprintf(stderr,
                         "[d3d12]   -> generic DEVICE_REMOVED; set ZEN_D3D12_DRED=1 for the faulting VA\n");
            break;
    }
    ComPtr<ID3D12DeviceRemovedExtendedData> dred;
    if (SUCCEEDED(device->QueryInterface(IID_PPV_ARGS(&dred)))) {
        D3D12_DRED_PAGE_FAULT_OUTPUT pf{};
        if (SUCCEEDED(dred->GetPageFaultAllocationOutput(&pf)) && pf.PageFaultVA != 0) {
            g_fault_va = pf.PageFaultVA;
            std::fprintf(stderr, "[d3d12]   DRED page-fault VA=0x%llx\n",
                         static_cast<unsigned long long>(pf.PageFaultVA));
        }
        D3D12_DRED_AUTO_BREADCRUMBS_OUTPUT bc{};
        if (SUCCEEDED(dred->GetAutoBreadcrumbsOutput(&bc))) {
            const D3D12_AUTO_BREADCRUMB_NODE* node = bc.pHeadAutoBreadcrumbNode;
            for (int i = 0; node && i < 4; ++i, node = node->pNext) {
                const UINT32 done = node->pLastBreadcrumbValue ? *node->pLastBreadcrumbValue : 0u;
                std::fprintf(stderr,
                             "[d3d12]   DRED cmdlist ops=%u last_completed=%u\n",
                             node->BreadcrumbCount, done);
                // Name every op in the list plus the one that did not complete.
                if (node->pCommandHistory && node->BreadcrumbCount) {
                    for (UINT32 k = 0; k < node->BreadcrumbCount; ++k) {
                        std::fprintf(stderr, "[d3d12]     op[%u]=%s%s\n", k,
                                     breadcrumb_op_name(node->pCommandHistory[k]),
                                     k == done ? "   <== NOT COMPLETED" : "");
                    }
                }
            }
        }
    }
}

// A buffer freed while a submission may still read it is a use-after-free that the GPU
// reports as a page fault much later, and at an address that has already been handed to
// a smaller allocation. Moving the old resource to `retired` keeps its VA mapped until
// the next wait, which is the first point at which the queue is known to be drained.
void retire(State& s, ComPtr<ID3D12Resource>& res) {
    if (res) {
        s.retired.push_back(std::move(res));
    }
    res.Reset();
}

// A page fault names only an address. Printing every range the backend still holds
// separates "read past the end of a live buffer" from "read a buffer that was
// released", which are different bugs with different fixes.
void dump_live_ranges(State& s) {
    if (!g_fault_va) {
        return;
    }
    auto show = [](const char* tag, ID3D12Resource* r) {
        if (!r) {
            return;
        }
        const std::uint64_t va = r->GetGPUVirtualAddress();
        const std::uint64_t width = r->GetDesc().Width;
        const bool hit = g_fault_va >= va && g_fault_va < va + width;
        std::fprintf(stderr, "[d3d12]   live %-8s va=0x%llx bytes=%llu%s\n", tag,
                     static_cast<unsigned long long>(va),
                     static_cast<unsigned long long>(width),
                     hit ? "   <== FAULT INSIDE" : "");
    };
    show("stage", s.stage.Get());
    show("xbuf", s.xbuf.Get());
    show("ybuf", s.ybuf.Get());
    show("params", s.params.Get());
    show("kcache", s.kcache.Get());
    show("vcache", s.vcache.Get());
    show("fa_q", s.fa_q.Get());
    show("fa_qup", s.fa_qup.Get());
    show("fa_qdev", s.fa_qdev.Get());
    show("datt", s.datt.Get());
    show("dq", s.dq.Get());
    show("hbuf", s.hbuf.Get());
    show("fbuf", s.fbuf.Get());
    show("qact", s.qact.Get());
    show("wbuf", s.wbuf.Get());
    show("nbuf", s.nbuf.Get());
    show("front", s.front_dev.Get());
    show("xscale", s.gemm_xscale.Get());
    for (const auto& kv : s.weights) {
        show("weights", kv.second.quants.Get());
    }
}

ComPtr<ID3D12Resource> create_buffer(ID3D12Device* device, std::uint64_t bytes,
                                     D3D12_HEAP_TYPE heap, D3D12_RESOURCE_STATES state,
                                     D3D12_RESOURCE_FLAGS flags = D3D12_RESOURCE_FLAG_NONE) {
    D3D12_HEAP_PROPERTIES props{};
    props.Type = heap;
    props.CPUPageProperty = D3D12_CPU_PAGE_PROPERTY_UNKNOWN;
    props.MemoryPoolPreference = D3D12_MEMORY_POOL_UNKNOWN;
    props.CreationNodeMask = 1;
    props.VisibleNodeMask = 1;

    D3D12_RESOURCE_DESC desc{};
    desc.Dimension = D3D12_RESOURCE_DIMENSION_BUFFER;
    desc.Width = bytes ? bytes : 4;
    desc.Height = 1;
    desc.DepthOrArraySize = 1;
    desc.MipLevels = 1;
    desc.Format = DXGI_FORMAT_UNKNOWN;
    desc.SampleDesc.Count = 1;
    desc.Layout = D3D12_TEXTURE_LAYOUT_ROW_MAJOR;
    desc.Flags = flags;

    ComPtr<ID3D12Resource> res;
    HRESULT hr = device->CreateCommittedResource(&props, D3D12_HEAP_FLAG_NONE, &desc, state, nullptr,
                                               IID_PPV_ARGS(&res));
    const char* trace_env = std::getenv("ZEN_D3D12_TRACE");
    if (FAILED(hr)) {
        // Report the first removal once; afterwards every allocation fails and the
        // log would be nothing but repeats of the same reason code.
        report_device_removed(device, "create_buffer");
        if (trace_env && trace_env[0] == '1') {
            static bool printed = false;
            if (!printed) {
                printed = true;
                std::printf("[d3d12] create_buffer FAILED: bytes=%llu heap=%d state=0x%x hr=0x%08x\n",
                            (unsigned long long)bytes, heap, state, hr);
            }
        }
        return nullptr;
    }
    // Device VAs are what a recorded root SRV still points at after the resource is
    // gone, so a page fault can only be attributed by matching its address against the
    // allocations in the trace.
    if (trace_env && trace_env[0] == '1') {
        std::printf("[d3d12] alloc va=0x%llx bytes=%llu heap=%d\n",
                    static_cast<unsigned long long>(res->GetGPUVirtualAddress()),
                    static_cast<unsigned long long>(bytes), static_cast<int>(heap));
        std::fflush(stdout);
    }
    return res;
}

// Adds device time to a component. The op count and fence wait are attributed
// centrally by execute_and_wait(), so this only fills in the GPU-time column.
void note_dev(State& s, Comp c, std::uint64_t dev_us) {
    if (!s.trace) {
        return;
    }
    s.comp_stats[static_cast<int>(c)].dev_us += dev_us;
}

// Attributes a group of ops that share one measured bracket but not one command
// list (the multi-layer pipeline records every layer into a single submission).
// execute_and_wait() owns ops/submits for per-list paths; this owns it for the
// paths that wait directly, which is why decode used to report dev=0 and an
// idle share of 100%.
void note_group(State& s, Comp c, std::uint64_t ops, std::uint64_t dev_us) {
    if (!s.trace) {
        return;
    }
    auto& e = s.comp_stats[static_cast<int>(c)];
    e.ops += ops;
    e.dev_us += dev_us;
}

// Prints the per-component decomposition. dev_us comes from GPU timestamp queries,
// wait_us from the fence; the difference is time the queue spent idle waiting for the
// GPU, which is where fixed per-submission latency shows up.
void print_trace_report() {
    State& s = state();
    if (!s.trace) {
        std::cout << "[trace] per-op tracing disabled (set ZEN_D3D12_TRACE=1)" << std::endl;
        return;
    }
    std::cout << "\n     component        ops  submits     dev us    wait us    idle us"
              << std::endl;
    std::uint64_t tot_dev = 0, tot_wait = 0, tot_ops = 0, tot_submits = 0;
    auto row = [](const char* name, const State::CompStat& e) {
        const std::uint64_t idle = e.wait_us > e.dev_us ? e.wait_us - e.dev_us : 0;
        std::printf("     %-15s %5llu %8llu %10llu %10llu %10llu\n", name,
                    static_cast<unsigned long long>(e.ops),
                    static_cast<unsigned long long>(e.submits),
                    static_cast<unsigned long long>(e.dev_us),
                    static_cast<unsigned long long>(e.wait_us),
                    static_cast<unsigned long long>(idle));
    };
    for (int i = 0; i < static_cast<int>(Comp::Count); ++i) {
        const auto& e = s.comp_stats[i];
        if (!e.ops) {
            continue;
        }
        const char* name = i == static_cast<int>(Comp::Projections) ? "projections"
                           : i == static_cast<int>(Comp::FfnUpDown) ? "ffn"
                           : i == static_cast<int>(Comp::FfnFused)   ? "ffn-fused"
                           : i == static_cast<int>(Comp::Norms)      ? "norms"
                                                                     : "residual";
        row(name, e);
        tot_ops += e.ops;
        tot_submits += e.submits;
        tot_dev += e.dev_us;
        tot_wait += e.wait_us;
    }
    const std::uint64_t tot_idle = tot_wait > tot_dev ? tot_wait - tot_dev : 0;
    std::printf("     %-15s %5llu %8llu %10llu %10llu %10llu\n", "TOTAL",
                static_cast<unsigned long long>(tot_ops),
                static_cast<unsigned long long>(tot_submits),
                static_cast<unsigned long long>(tot_dev),
                static_cast<unsigned long long>(tot_wait),
                static_cast<unsigned long long>(tot_idle));
    if (tot_wait) {
        std::printf("     idle share of fence time: %.1f%%\n",
                    100.0 * static_cast<double>(tot_idle) / static_cast<double>(tot_wait));
    }
    // Only components that submit one list per op have a bracket covering the whole
    // submission; on those, dev vs wait IS kernel vs queue round trip. Fused
    // components bracket part of a longer list, so their dev is a lower bound and
    // they are deliberately left out of this line.
    {
        std::uint64_t per_op_dev = 0, per_op_wait = 0, per_op_subs = 0;
        for (int i = 0; i < static_cast<int>(Comp::Count); ++i) {
            const auto& e = s.comp_stats[i];
            if (!e.submits || e.ops != e.submits) continue;
            per_op_dev += e.dev_us;
            per_op_wait += e.wait_us;
            per_op_subs += e.submits;
        }
        if (per_op_subs) {
            const double subs = static_cast<double>(per_op_subs);
            const double kernel = static_cast<double>(per_op_dev) / subs;
            const double fence = static_cast<double>(per_op_wait) / subs;
            std::printf("     per-op submit:  kernel %.1f us, fence %.1f us, overhead %.1f us "
                        "(%.0f%%)\n",
                        kernel, fence, fence - kernel,
                        fence > 0.0 ? 100.0 * (fence - kernel) / fence : 0.0);
        }
    }
    if (s.trace && s.ts_read) {
        // Marker intervals, not kernel times: gate|up and attn-norm|qkv share a dispatch boundary with no separable split, so each prints as one row.
        static const char* const kStage[10] = {"attn-norm+qkv", "qk-norm", "rope",
                                               "kv-append",    "flash",   "ffn-pre",
                                               "ffn-gate+up",  "ffn-silu", "ffn-down",
                                               "ffn-addn"};
        if (!s.stage_layers) {
            // Carried lists (ZEN_D3D12_PREFILL_ONE_SUBMIT) return before the stage split,
            // so there is nothing to divide by rather than a zero-layer table.
            std::printf("     prefill layer stages        none - carried lists do not resolve"
                        " the stage table");
            std::cout << std::endl;
        } else {
            std::uint64_t tot = 0;
            for (int i = 0; i < 10; ++i) tot += s.stage_us[i];
            const double layers = static_cast<double>(s.stage_layers);
            std::printf("     prefill layer stages        us/layer    share"
                        "  (layers=%llu tokens=%u)",
                        (unsigned long long)s.stage_layers,
                        static_cast<unsigned>(s.stage_tokens));
            std::cout << std::endl;
            for (int i = 0; i < 10; ++i) {
                const double per = static_cast<double>(s.stage_us[i]) / layers;
                const double share = tot ? 100.0 * static_cast<double>(s.stage_us[i]) /
                                               static_cast<double>(tot)
                                         : 0.0;
                std::printf("     %-16s %9.1f %7.1f%%", kStage[i], per, share);
                std::cout << std::endl;
            }
            std::printf("     %-16s %9.1f", "layer total",
                        static_cast<double>(tot) / layers);
            std::cout << std::endl;
            // The rows above must tile the layer's stamped bracket, and the bracket must
            // fit inside the host time the layer cost (record + submit + wait). layers *
            // layer host is the slice of the prefill wall these layer calls account for;
            // anything beyond it ran outside the layer calls (setup, first-touch, KV).
            const double bracket = static_cast<double>(s.stage_bracket_us) / layers;
            const double host = static_cast<double>(s.stage_host_us) / layers;
            std::printf("     %-16s %9.1f %7.1f%%", "layer bracket", bracket,
                        bracket > 0.0 ? 100.0 * static_cast<double>(tot) / layers / bracket
                                      : 0.0);
            std::cout << std::endl;
            std::printf("     %-16s %9.1f", "layer host", host);
            std::cout << std::endl;
            std::printf("     %-16s %9.1f", "host - bracket", host - bracket);
            std::cout << std::endl;
            std::printf("     %-16s %9.1f  (%llu layers x host; the rest of the prefill wall"
                        " - lm head, logits copy, setup - is outside the layer calls)",
                        "layers, total", host * layers,
                        (unsigned long long)s.stage_layers);
            std::cout << std::endl;
        }
    }
    std::cout.flush();
}

bool wait_gpu(State& s);

bool wait_gpu(State& s) {
    // Signal is queue-acceptance cost, not GPU cost: it belongs with the submit, and
    // keeping it out of the wait is what makes the three-way layer split add up.
    const auto signal_start = std::chrono::steady_clock::now();
    const std::uint64_t value = ++s.fence_value;
    if (FAILED(s.queue->Signal(s.fence.Get(), value))) {
        return false;
    }
    s.last_signal_us = static_cast<std::uint64_t>(
        std::chrono::duration_cast<std::chrono::microseconds>(
            std::chrono::steady_clock::now() - signal_start)
            .count());
    const auto wait_start = std::chrono::steady_clock::now();
    // Both success paths must stamp the wait: the spin returns straight out of the loop
    // as soon as the fence retires, which on a deep prefill queue is the common path.
    const auto wait_done = [&s, &wait_start] {
        s.last_wait_us = static_cast<std::uint64_t>(
            std::chrono::duration_cast<std::chrono::microseconds>(
                std::chrono::steady_clock::now() - wait_start)
                .count());
    };
    if (s.fence->GetCompletedValue() < value) {
        // A decode-sized dispatch retires in tens of microseconds, while the
        // SetEventOnCompletion/WaitForSingleObject round trip alone costs more
        // than that. Spin for a bounded window, then block for anything longer.
        LARGE_INTEGER frequency{}, started{}, now{};
        QueryPerformanceFrequency(&frequency);
        QueryPerformanceCounter(&started);
        for (;;) {
            if (s.fence->GetCompletedValue() >= value) {
                wait_done();
                return true;
            }
            _mm_pause();
            QueryPerformanceCounter(&now);
            const double elapsed_us = static_cast<double>(now.QuadPart - started.QuadPart) *
                                      1000000.0 / static_cast<double>(frequency.QuadPart);
            if (elapsed_us > kSpinWaitUs) {
                break;
            }
        }
        if (s.fence->GetCompletedValue() < value) {
            if (FAILED(s.fence->SetEventOnCompletion(value, s.fence_event))) {
                return false;
            }
            WaitForSingleObject(s.fence_event, INFINITE);
        }
    }
    // Reaching here proves the queue drained the work submitted before the signal, which
    // is the first safe point to release buffers that were replaced while in flight.
    s.retired.clear();

    // A TDR'd dispatch still signals the fence, so "the wait returned" is not proof
    // the work succeeded. Ask the device directly before the caller reuses anything.
    if (FAILED(s.device->GetDeviceRemovedReason())) {
        report_device_removed(s.device.Get(), "wait_gpu");
        dump_live_ranges(s);
        return false;
    }
    wait_done();
    return true;
}

// Submits the closed command list and blocks to completion, recording the CPU-side
// queue cost separately from the fence wait. The split decides the fix: a large
// queue_us means the driver is slow to accept many small command lists (fewer, bigger
// lists), a large wait_us means the GPU is slow to retire them (fewer submissions).
bool execute_and_wait(State& s) {
    const auto queue_start = std::chrono::steady_clock::now();
    ID3D12CommandList* lists[] = {s.list.Get()};
    ++s.stats.submits;
    s.queue->ExecuteCommandLists(1, lists);
    const std::uint64_t exec_us = static_cast<std::uint64_t>(
        std::chrono::duration_cast<std::chrono::microseconds>(
            std::chrono::steady_clock::now() - queue_start)
            .count());
    s.stats.queue_us += exec_us;

    const auto fence_start = std::chrono::steady_clock::now();
    if (!wait_gpu(s)) {
        return false;
    }
    // Submit is the queue half of the hand-off: the ExecuteCommandLists call plus the
    // Signal that wait_gpu issued. The fence block that follows is timed separately by
    // wait_gpu, so record + submit + wait tile the layer's host time exactly once.
    s.last_submit_us = exec_us + s.last_signal_us;
    const std::uint64_t waited = static_cast<std::uint64_t>(
        std::chrono::duration_cast<std::chrono::microseconds>(
            std::chrono::steady_clock::now() - fence_start)
            .count());
    s.stats.wait_us += waited;
    if (s.trace) {
        auto& e = s.comp_stats[static_cast<int>(s.current_comp)];
        ++e.ops;
        ++e.submits;
        e.wait_us += waited;
    }
    return true;
}

// Adds the GPU time between stamps[lo] and stamps[hi] as resolved by the retired
// command list. No-op without the trace flag, and never trusts a non-increasing pair.
void accumulate_gpu_us(State& s, std::uint64_t& out, unsigned lo, unsigned hi) {
    if (!s.trace) {
        return;
    }
    std::uint64_t* stamps = nullptr;
    const D3D12_RANGE range{0, 3 * sizeof(std::uint64_t)};
    if (FAILED(s.ts_read->Map(0, &range, reinterpret_cast<void**>(&stamps)))) {
        return;
    }
    if (stamps[hi] > stamps[lo]) {
        // `out` only: this bracket is one of several that can cover a given list (the
        // fused layer path brackets both stages and the whole list), so feeding the
        // headline counter from here double-counts. stats.gpu_us is filled from the
        // stage deltas, which tile each layer exactly once.
        out += static_cast<std::uint64_t>(
            static_cast<double>(stamps[hi] - stamps[lo]) * 1000000.0 /
            static_cast<double>(s.ts_freq));
    }
    const D3D12_RANGE none{0, 0};
    s.ts_read->Unmap(0, &none);
}

bool build_root_signature(State& s) {
    // Slot 5 is the per-token activation scale the GEMM needs now that it runs on
    // DP4A (int8 activations). Unused by every other shader.
    D3D12_ROOT_PARAMETER params[10]{};
    params[0].ParameterType = D3D12_ROOT_PARAMETER_TYPE_CBV;
    params[0].Descriptor.ShaderRegister = 0;
    params[0].Descriptor.RegisterSpace = 0;
    params[0].ShaderVisibility = D3D12_SHADER_VISIBILITY_ALL;
    for (std::uint32_t i = 0; i < 4; ++i) {
        params[1 + i].ParameterType = D3D12_ROOT_PARAMETER_TYPE_SRV;
        params[1 + i].Descriptor.ShaderRegister = i;
        params[1 + i].Descriptor.RegisterSpace = 0;
        params[1 + i].ShaderVisibility = D3D12_SHADER_VISIBILITY_ALL;
    }
    params[5].ParameterType = D3D12_ROOT_PARAMETER_TYPE_UAV;
    params[5].Descriptor.ShaderRegister = 0;
    params[5].Descriptor.RegisterSpace = 0;
    params[5].ShaderVisibility = D3D12_SHADER_VISIBILITY_ALL;

    // Slots 6/7 are the KV cache UAVs (u1/u2). The attention kernel reads the caches as
    // RWByteAddressBuffer so decode can keep them in UNORDERED_ACCESS permanently and
    // write the current token's rows straight from compute - no per-layer transitions
    // and no CopyBufferRegion on the 256MB cache buffers. Shaders that do not declare
    // u1/u2 simply ignore the two extra root arguments.
    params[6].ParameterType = D3D12_ROOT_PARAMETER_TYPE_UAV;
    params[6].Descriptor.ShaderRegister = 1;
    params[6].Descriptor.RegisterSpace = 0;
    params[6].ShaderVisibility = D3D12_SHADER_VISIBILITY_ALL;
    params[7].ParameterType = D3D12_ROOT_PARAMETER_TYPE_UAV;
    params[7].Descriptor.ShaderRegister = 2;
    params[7].Descriptor.RegisterSpace = 0;
    params[7].ShaderVisibility = D3D12_SHADER_VISIBILITY_ALL;

    // Slots 8/9 are the producer-fused quantize UAVs (u3/u4): the qact int8
    // acts + scale table the *_fuseq producer kernels (rms/silu/attention)
    // write alongside their fp32 output. Unbound (null descriptor) for every
    // other shader, which does not declare u3/u4.
    params[8].ParameterType = D3D12_ROOT_PARAMETER_TYPE_UAV;
    params[8].Descriptor.ShaderRegister = 3;
    params[8].Descriptor.RegisterSpace = 0;
    params[8].ShaderVisibility = D3D12_SHADER_VISIBILITY_ALL;
    params[9].ParameterType = D3D12_ROOT_PARAMETER_TYPE_UAV;
    params[9].Descriptor.ShaderRegister = 4;
    params[9].Descriptor.RegisterSpace = 0;
    params[9].ShaderVisibility = D3D12_SHADER_VISIBILITY_ALL;

    D3D12_ROOT_SIGNATURE_DESC desc{};
    desc.NumParameters = 10;
    desc.pParameters = params;
    desc.NumStaticSamplers = 0;
    desc.pStaticSamplers = nullptr;
    desc.Flags = D3D12_ROOT_SIGNATURE_FLAG_NONE;

    ComPtr<ID3DBlob> blob;
    ComPtr<ID3DBlob> error;
    if (FAILED(D3D12SerializeRootSignature(&desc, D3D_ROOT_SIGNATURE_VERSION_1,
                                           blob.GetAddressOf(), error.GetAddressOf()))) {
        return false;
    }
    return SUCCEEDED(s.device->CreateRootSignature(0, blob->GetBufferPointer(),
                                                   blob->GetBufferSize(),
                                                   IID_PPV_ARGS(&s.root)));
}

ComPtr<ID3D12PipelineState> build_pso(State& s, const void* code, std::size_t size) {
    D3D12_COMPUTE_PIPELINE_STATE_DESC desc{};
    desc.pRootSignature = s.root.Get();
    desc.CS.pShaderBytecode = code;
    desc.CS.BytecodeLength = size;
    desc.NodeMask = 0;
    desc.Flags = D3D12_PIPELINE_STATE_FLAG_NONE;
    
    // Enable Shader Execution Reordering (SER) when supported (OPTIONS22)
    if (g_features.shader_execution_reordering) {
        // Check if the device supports the flag
        #if defined(D3D12_PIPELINE_STATE_FLAG_ALLOW_SHADER_EXECUTION_REORDERING)
        desc.Flags |= D3D12_PIPELINE_STATE_FLAG_ALLOW_SHADER_EXECUTION_REORDERING;
        #endif
    }
    
    ComPtr<ID3D12PipelineState> pso;
    if (FAILED(s.device->CreateComputePipelineState(&desc, IID_PPV_ARGS(&pso)))) {
        // Retry without SER flag if it fails
        desc.Flags = D3D12_PIPELINE_STATE_FLAG_NONE;
        if (FAILED(s.device->CreateComputePipelineState(&desc, IID_PPV_ARGS(&pso)))) {
            return nullptr;
        }
    }
    return pso;
}

bool reserve_scratch(State& s, std::size_t x_bytes, std::size_t y_bytes);

// Agility runtime version staged next to this executable, taken from D3D12Core.dll's
// fixed file version (1.722.0.x -> 722), or 0 when the file or its version resource is
// missing. The D3D12 loader pairs that DLL with the D3D12SDKVersion this executable
// exports and refuses to create a device when they disagree; without this check the
// symptom is a device that never opens, which reads as "the GPU is slow".
unsigned staged_agility_version() {
    wchar_t exe[MAX_PATH]{};
    const DWORD len = GetModuleFileNameW(nullptr, exe, MAX_PATH);
    if (!len || len >= MAX_PATH) return 0;
    std::wstring path(exe, exe + len);
    const std::size_t slash = path.find_last_of(L"\\/");
    if (slash == std::wstring::npos) return 0;
    path.resize(slash + 1);
    path += L"D3D12Core.dll";
    DWORD ignored = 0;
    const DWORD bytes = GetFileVersionInfoSizeW(path.c_str(), &ignored);
    if (!bytes) return 0;
    std::vector<unsigned char> buffer(bytes);
    if (!GetFileVersionInfoW(path.c_str(), 0, bytes, buffer.data())) return 0;
    VS_FIXEDFILEINFO* fixed = nullptr;
    UINT fixed_size = 0;
    if (!VerQueryValueW(buffer.data(), L"\\", reinterpret_cast<void**>(&fixed), &fixed_size) ||
        !fixed || fixed_size < sizeof(VS_FIXEDFILEINFO)) {
        return 0;
    }
    // dwFileVersionMS is (major << 16) | minor: 1.722.0.x yields 722.
    return LOWORD(fixed->dwFileVersionMS);
}

// Printed without the trace flag: a backend that failed to initialize makes every
// prefill and decode step run on the CPU path, which is an order of magnitude slower but
// otherwise indistinguishable in the output. Measured on an RX 9070 XT, Llama-3.2-1B
// Q8_0: 4,915 prefill tok/s on the device against 105 tok/s on the CPU path.
void report_init_failure(const State& s) {
    const unsigned exported = agility_version();
    const unsigned staged = staged_agility_version();
    std::fprintf(stderr,
                 "[d3d12] ============ D3D12 BACKEND UNAVAILABLE: RUNNING ON CPU ============\n"
                 "[d3d12] Every prefill and decode step below runs on the CPU path: 4,915 ->\n"
                 "[d3d12] 105 prefill tok/s on Llama-3.2-1B Q8_0 (RX 9070 XT). Not GPU time.\n");
    const unsigned long hr = static_cast<unsigned long>(s.device_hr);
    if (hr) {
        // Named so the log needs no HRESULT lookup. These two are what a build or
        // deployment mistake produces: a runtime that is present but not the version
        // the export asks for, and no runtime found at all.
        const char* why = "";
        if (hr == 0x887E0003ul) {
            why = " (D3D12_ERROR_INVALID_REDIST)";
        } else if (hr == 0x887A002Dul) {
            why = " (DXGI_ERROR_SDK_COMPONENT_MISSING)";
        }
        std::fprintf(stderr, "[d3d12] D3D12CreateDevice failed: hr=0x%08lx%s\n", hr, why);
    } else {
        std::fprintf(stderr, "[d3d12] Failed before a device was created.\n");
    }
    std::fprintf(stderr, "[d3d12] This executable exports D3D12SDKVersion=%u (Agility 1.%u).\n",
                 exported, exported);
    if (!staged) {
        std::fprintf(stderr,
                     "[d3d12] No readable D3D12Core.dll beside it: the Agility runtime must\n"
                     "[d3d12] be staged in the executable's directory.\n");
    } else if (staged == exported) {
        std::fprintf(stderr,
                     "[d3d12] D3D12Core.dll beside it is 1.%u: versions match, so this is\n"
                     "[d3d12] not a mismatch (check the adapter and driver instead).\n",
                     staged);
    } else {
        std::fprintf(stderr,
                     "[d3d12] D3D12Core.dll beside it is 1.%u -- MISMATCH: the loader\n"
                     "[d3d12] rejects a runtime that differs from the export. Rebuild with\n"
                     "[d3d12] -DZEN_D3D12_AGILITY_DIR pointing at the 1.%u runtime.\n",
                     staged, exported);
    }
    std::fprintf(stderr,
                 "[d3d12] ZEN_D3D12_TRACE=1 for the full log; ZEN_BACKEND=cpu to opt out.\n"
                 "[d3d12] ====================================================================\n");
    std::fflush(stderr);
}

bool init_locked(State& s) {
    if (s.ready) {
        return true;
    }
    if (s.failed) {
        return false;
    }

    // Set trace flag early so failure paths can report
    const char* trace_env = std::getenv("ZEN_D3D12_TRACE");
    s.trace = trace_env && trace_env[0] == '1';

    // Every way out of this function that leaves the device unusable lands here, so the
    // warning cannot be skipped by a caller that never checks the return value. It prints
    // once per attempt because the entry guard above refuses to run again while s.failed
    // is set, and shutdown() clears that flag - a later attempt reports for itself.
    auto fail = [&s] {
        s.failed = true;
        report_init_failure(s);
        return false;
    };


    // Require a genuine 12.1 device: the shaders are SM 6.0 but the feature level
    // is what the caller asked for, and refusing early keeps the failure obvious.
    // Opt-in validation: ZEN_D3D12_DRED=1 turns on DRED (fault VA + breadcrumbs) and
    // the debug layer, which is the only way to see an illegal resource state or an
    // out-of-bounds descriptor before the device disappears.
    {
        const char* dred_env = std::getenv("ZEN_D3D12_DRED");
        if (dred_env && dred_env[0] == '1') {
            ComPtr<ID3D12DeviceRemovedExtendedDataSettings> dred_settings;
            if (SUCCEEDED(D3D12GetDebugInterface(IID_PPV_ARGS(&dred_settings)))) {
                dred_settings->SetAutoBreadcrumbsEnablement(D3D12_DRED_ENABLEMENT_FORCED_ON);
                dred_settings->SetPageFaultEnablement(D3D12_DRED_ENABLEMENT_FORCED_ON);
            }
            ComPtr<ID3D12Debug> debug;
            if (SUCCEEDED(D3D12GetDebugInterface(IID_PPV_ARGS(&debug)))) {
                debug->EnableDebugLayer();
            }
        }
    }
    HRESULT device_hr = D3D12CreateDevice(nullptr, D3D_FEATURE_LEVEL_12_1, IID_PPV_ARGS(&s.device));
    if (FAILED(device_hr)) {
        // The shipped device-open used 12_1 only. On some machines the first
        // attempt fails even though a real adapter is present; fall back to 12_0
        // so the backend can come up on the installed adapter instead of skipping.
        std::fprintf(stderr, "[d3d12] init: D3D12CreateDevice(12_1) failed, trying 12_0\n");
        device_hr = D3D12CreateDevice(nullptr, D3D_FEATURE_LEVEL_12_0, IID_PPV_ARGS(&s.device));
        // Kept for the failure report: an Agility mismatch surfaces here as
        // DXGI_ERROR_SDK_COMPONENT_MISSING and is worth naming, not just logging.
        s.device_hr = static_cast<long>(device_hr);
        if (FAILED(device_hr)) {
        return fail();
    }
    }
    D3D_FEATURE_LEVEL requested[] = {D3D_FEATURE_LEVEL_12_2, D3D_FEATURE_LEVEL_12_1};
    D3D12_FEATURE_DATA_FEATURE_LEVELS levels{};
    levels.pFeatureLevelsRequested = requested;
    levels.NumFeatureLevels = 2;
    if (SUCCEEDED(s.device->CheckFeatureSupport(D3D12_FEATURE_FEATURE_LEVELS, &levels,
                                                sizeof(levels)))) {
        s.adapter.feature_level =
            (levels.MaxSupportedFeatureLevel == D3D_FEATURE_LEVEL_12_2) ? 122 : 121;
    }

    // Agility SDK activation and ReBAR evidence.
    s.adapter.agility_sdk_version = agility_version();
    // Query ALL D3D12 options (12-22) for modern features
    query_d3d12_features(s);
    
    // GPU upload heaps are the only D3D12 feature that consumes Resizable BAR, and
    // on a discrete GPU the runtime only reports them when the whole VRAM is
    // CPU-visible. So this single flag is the only in-process answer to "is ReBAR
    // actually live here"; there is no dedicated ReBAR query.
    // Enable by default when ReBAR is live (GPU upload heap supported on discrete GPU)
    // since it eliminates PCIe crossings for per-token activation/param buffers.
    if (s.adapter.gpu_upload_heap_supported && !g_features.uma) {
        g_gpu_upload_heap = true;
    }
    // Allow explicit override
    if (const char* e = std::getenv("ZEN_D3D12_GPU_UPLOAD"); e) {
        g_gpu_upload_heap = (e[0] == '1') && s.adapter.gpu_upload_heap_supported;
    }

    if (ComPtr<IDXGIFactory4> factory;
        SUCCEEDED(CreateDXGIFactory1(IID_PPV_ARGS(&factory)))) {
        ComPtr<IDXGIAdapter1> adapter;
        const LUID luid = s.device->GetAdapterLuid();
        if (SUCCEEDED(factory->EnumAdapterByLuid(luid, IID_PPV_ARGS(&adapter)))) {
            DXGI_ADAPTER_DESC desc{};
            if (SUCCEEDED(adapter->GetDesc(&desc))) {
                WideCharToMultiByte(CP_UTF8, 0, desc.Description, -1, s.adapter.name,
                                    static_cast<int>(sizeof(s.adapter.name)), nullptr, nullptr);
                s.adapter.dedicated_vram = desc.DedicatedVideoMemory;
                s.adapter.shared_memory = desc.SharedSystemMemory;
            }
            // The heap size above is a ceiling, not a promise: DXGI 1.4 reports what
            // this process may actually commit from the local segment right now, and
            // another game or the desktop compositor holding VRAM lowers it below the
            // heap size. Keep the interface; residency_budget reads it on demand.
            adapter.As(&s.adapter3);
        }
    }
    // One line so a log can explain the residency decisions that follow, and so a user
    // whose VRAM is half taken can see why the model stayed smaller than it could be.
    // A failed query leaves local_budget at 0, which is reported as unavailable rather
    // than as "0 MB": that would read as a GPU with no VRAM while the model loads fine.
    if (s.adapter.dedicated_vram || s.adapter.local_budget) {
        const std::uint64_t budget = residency_budget(s);
        if (s.adapter.local_budget) {
            std::printf("[d3d12] vram heap=%llu MB local_budget=%llu MB in_use=%llu MB "
                        "residency_budget=%llu MB\n",
                        static_cast<unsigned long long>(s.adapter.dedicated_vram >> 20),
                        static_cast<unsigned long long>(s.adapter.local_budget >> 20),
                        static_cast<unsigned long long>(s.adapter.local_usage >> 20),
                        static_cast<unsigned long long>(budget >> 20));
        } else {
            std::printf("[d3d12] vram heap=%llu MB local_budget=unavailable "
                        "residency_budget=%llu MB (heap-based)\n",
                        static_cast<unsigned long long>(s.adapter.dedicated_vram >> 20),
                        static_cast<unsigned long long>(budget >> 20));
        }
        std::fflush(stdout);
    }

    D3D12_COMMAND_QUEUE_DESC queue_desc{};
    queue_desc.Type = D3D12_COMMAND_LIST_TYPE_COMPUTE;
    queue_desc.Flags = D3D12_COMMAND_QUEUE_FLAG_NONE;
    if (FAILED(s.device->CreateCommandQueue(&queue_desc, IID_PPV_ARGS(&s.queue)))) {
        return fail();
    }
    if (FAILED(s.device->CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_COMPUTE,
                                                IID_PPV_ARGS(&s.allocator)))) {
        return fail();
    }
    if (FAILED(s.device->CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_COMPUTE, s.allocator.Get(),
                                           nullptr, IID_PPV_ARGS(&s.list)))) {
        return fail();
    }
    s.list->Close();
    if (FAILED(s.device->CreateFence(0, D3D12_FENCE_FLAG_NONE, IID_PPV_ARGS(&s.fence)))) {
        return fail();
    }
    s.fence_event = CreateEventExW(nullptr, nullptr, 0, EVENT_ALL_ACCESS);
    if (!s.fence_event) {
        return fail();
    }

    // Create async copy queue for KV cache operations
    D3D12_COMMAND_QUEUE_DESC copy_queue_desc{};
    copy_queue_desc.Type = D3D12_COMMAND_LIST_TYPE_COPY;
    copy_queue_desc.Flags = D3D12_COMMAND_QUEUE_FLAG_NONE;
    if (FAILED(s.device->CreateCommandQueue(&copy_queue_desc, IID_PPV_ARGS(&s.copy_queue)))) {
        return fail();
    }
    if (FAILED(s.device->CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_COPY,
                                                IID_PPV_ARGS(&s.copy_allocator)))) {
        return fail();
    }
    if (FAILED(s.device->CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_COPY, s.copy_allocator.Get(),
                                           nullptr, IID_PPV_ARGS(&s.copy_list)))) {
        return fail();
    }
    s.copy_list->Close();
    if (FAILED(s.device->CreateFence(0, D3D12_FENCE_FLAG_NONE, IID_PPV_ARGS(&s.copy_fence)))) {
        return fail();
    }
    s.copy_fence_event = CreateEventExW(nullptr, nullptr, 0, EVENT_ALL_ACCESS);
    if (!s.copy_fence_event) {
        return fail();
    }

    if (!build_root_signature(s)) {
        return fail();
    }
    s.pso_gemv = build_pso(s, zen_dx12_shaders::kQ8_0GemvCso, zen_dx12_shaders::kQ8_0GemvCsoSize);
    // DP4A decode path: built but never required (fall back to fp32 gemv when the
    // CSO is missing or the env gate is off).
    s.pso_gemv_dp4a = build_pso(s, zen_dx12_shaders::kQ8_0GemvDp4aCso, zen_dx12_shaders::kQ8_0GemvDp4aCsoSize);
    s.pso_quantize_acts = build_pso(s, zen_dx12_shaders::kQuantizeActsCso, zen_dx12_shaders::kQuantizeActsCsoSize);
    s.pso_rope = build_pso(s, zen_dx12_shaders::kRopeCso, zen_dx12_shaders::kRopeCsoSize);
    // Batched prefill RoPE: optional (default-off path). Null only disables the
    // GPU prefill rope; init must still succeed so the CPU fallback runs.
    s.pso_rope_prefill = build_pso(s, zen_dx12_shaders::kRopePrefillCso,
                                   zen_dx12_shaders::kRopePrefillCsoSize);
    s.pso_attn = build_pso(s, zen_dx12_shaders::kAttnCso, zen_dx12_shaders::kAttnCsoSize);
    // attention2 is optional: a failed build leaves pso_attn2 null and the
    // ZEN_D3D12_ATTN2=1 selection falls back to attention.hlsl, never fails init.
    s.pso_attn2 = build_pso(s, zen_dx12_shaders::kAttn2Cso, zen_dx12_shaders::kAttn2CsoSize);
    s.pso_attn3 = build_pso(s, zen_dx12_shaders::kAttn3Cso, zen_dx12_shaders::kAttn3CsoSize);
    s.pso_rms = build_pso(s, zen_dx12_shaders::kRmsNormCso, zen_dx12_shaders::kRmsNormCsoSize);
    s.pso_qknorm = build_pso(s, zen_dx12_shaders::kQkNormCso, zen_dx12_shaders::kQkNormCsoSize);
    s.pso_silu = build_pso(s, zen_dx12_shaders::kSiluMulCso, zen_dx12_shaders::kSiluMulCsoSize);
    s.pso_gemm = build_pso(s, zen_dx12_shaders::kQ8_0GemmCso, zen_dx12_shaders::kQ8_0GemmCsoSize);
    s.pso_gemm_q4k = build_pso(s, zen_dx12_shaders::kQ8_0GemmQ4kCso, zen_dx12_shaders::kQ8_0GemmQ4kCsoSize);
    s.pso_gemm_q1_0 = build_pso(s, zen_dx12_shaders::kQ1_0GemmCso, zen_dx12_shaders::kQ1_0GemmCsoSize);
    s.pso_gemm_q6_k = build_pso(s, zen_dx12_shaders::kQ6_KGemmCso, zen_dx12_shaders::kQ6_KGemmCsoSize);
    s.pso_gemm_sh = build_pso(s, zen_dx12_shaders::kQ8_0GemmShCso, zen_dx12_shaders::kQ8_0GemmShCsoSize);
    // GEMM v2 (256-thread groups, halved accumulators, bit-identical): optional,
    // selected by ZEN_D3D12_GEMM_V2=1; v1 stays the default until validated.
    s.pso_gemm_v2 = build_pso(s, zen_dx12_shaders::kQ8_0GemmV2Cso, zen_dx12_shaders::kQ8_0GemmV2CsoSize);
    // GEMM v3 (verify tile BLOCK_T=8, bit-identical): optional,
    // selected by ZEN_D3D12_GEMM_V3=1; v1 stays the default until validated.
    s.pso_gemm_v3 = build_pso(s, zen_dx12_shaders::kQ8_0GemmV3Cso, zen_dx12_shaders::kQ8_0GemmV3CsoSize);
    s.pso_gemm_t = build_pso(s, zen_dx12_shaders::kQ8_0GemmTCso, zen_dx12_shaders::kQ8_0GemmTCsoSize);
    s.pso_gemm_rt = build_pso(s, zen_dx12_shaders::kQ8_0GemmRtCso, zen_dx12_shaders::kQ8_0GemmRtCsoSize);
    s.pso_gemm_fused = build_pso(s, zen_dx12_shaders::kQ8_0GemmFusedCso, zen_dx12_shaders::kQ8_0GemmFusedCsoSize);
    s.pso_gemm_dp4a = build_pso(s, zen_dx12_shaders::kQ8_0GemmDp4aCso,
                                zen_dx12_shaders::kQ8_0GemmDp4aCsoSize);
    s.pso_gemm_i8 = build_pso(s, zen_dx12_shaders::kQ8_0GemmI8Cso,
                              zen_dx12_shaders::kQ8_0GemmI8CsoSize);
    s.pso_gemm_i8_split = build_pso(s, zen_dx12_shaders::kQ8_0GemmI8SplitCso,
                                    zen_dx12_shaders::kQ8_0GemmI8SplitCsoSize);
    s.pso_gemm_i8_reduce = build_pso(s, zen_dx12_shaders::kQ8_0GemmI8ReduceCso,
                                     zen_dx12_shaders::kQ8_0GemmI8ReduceCsoSize);
    s.pso_gemm_i8_pq = build_pso(s, zen_dx12_shaders::kQ8_0GemmI8PqCso,
                                 zen_dx12_shaders::kQ8_0GemmI8PqCsoSize);
    s.pso_gemm_i8_prep = build_pso(s, zen_dx12_shaders::kQ8_0GemmI8PrepCso,
                                   zen_dx12_shaders::kQ8_0GemmI8PrepCsoSize);
    s.pso_addn = build_pso(s, zen_dx12_shaders::kAddnCso, zen_dx12_shaders::kAddnCsoSize);
    s.pso_flash_attn = build_pso(s, zen_dx12_shaders::kFlashAttnCso, zen_dx12_shaders::kFlashAttnCsoSize);
    s.pso_flash_tile = build_pso(s, zen_dx12_shaders::kFlashAttnTileCso,
                                 zen_dx12_shaders::kFlashAttnTileCsoSize);
    s.pso_flash_keys = build_pso(s, zen_dx12_shaders::kFlashAttnKeysCso,
                                 zen_dx12_shaders::kFlashAttnKeysCsoSize);
    s.pso_flash_keys64 = build_pso(s, zen_dx12_shaders::kFlashAttnKeys64Cso,
                                   zen_dx12_shaders::kFlashAttnKeys64CsoSize);
    // Producer-fused quantize variants (ZEN_D3D12_DP4A_FUSEQ=1): optional,
    // like the DP4A pair above - a missing CSO just disables the fused path.
    s.pso_rms_fuse = build_pso(s, zen_dx12_shaders::kRmsNormFusedCso,
                               zen_dx12_shaders::kRmsNormFusedCsoSize);
    s.pso_silu_fuse = build_pso(s, zen_dx12_shaders::kSiluFusedCso,
                                zen_dx12_shaders::kSiluFusedCsoSize);
    s.pso_attn_fuse = build_pso(s, zen_dx12_shaders::kAttnFusedCso,
                                zen_dx12_shaders::kAttnFusedCsoSize);
    // The fp32 and DP4A gemv CSOs are mandatory (decode needs one of them).
    if (!s.pso_gemv || !s.pso_gemm || !s.pso_silu || !s.pso_rms || !s.pso_addn ||
        !s.pso_rope || !s.pso_attn || !s.pso_flash_attn) {
        return fail();
    }

    // Two slots past the batch range are reserved for the fused FFN path's two
    // residual adds, which must not alias a batch slot that a matvec group uses.
    // 24576 bytes: the legacy slots below 8192 are unchanged - lone matvec (0),
    // gemm/rms (256), addn (768), the batch slots (512+256*i), rope (1024/1536),
    // attention (1280), the whole-layer path's seven gemv slots, two norms, two
    // residual adds and a SiLU (4096..6928) and the fused LM head (7168/7424).
    // Above 8192 live the pipeline's per-layer attention parameters, one 256B slot
    // per layer (root CBV addresses must be 256B aligned, hence the stride): the
    // attention cbuffer is the only per-layer-varying parameter set (kv_base/
    // v_base), and a shared slot would make every layer execute with the last
    // layer's cache-slice offsets because the GPU reads upload-heap CBVs at
    // execution time, after all record-time writes are done. 64 layers max
    // (layer_decode_pipeline cap) -> 8192 + 64*256 = 24576.
    s.params = create_buffer(s.device.Get(), 8192 + 64 * 256, upload_heap_type(),
                             upload_heap_state());
    if (!s.params) {
        return fail();
    }
    if (FAILED(s.params->Map(0, nullptr, &s.params_cpu))) {
        return fail();
    }

    if (s.trace) {
        D3D12_QUERY_HEAP_DESC query_desc{};
        query_desc.Type = D3D12_QUERY_HEAP_TYPE_TIMESTAMP;
        // Pipeline needs 16 layers * 2 queries = 32. Prefill needs 4. Layer-0 op
        // stamps occupy 41..57 and the pre-attention bisection probes 70..73, so the
        // heap is oversized to 128 to keep room for diagnostics.
        query_desc.Count = 128;
        query_desc.NodeMask = 0;
        if (FAILED(s.device->CreateQueryHeap(&query_desc, IID_PPV_ARGS(&s.ts_heap)))) {
            return fail();
        }
        s.ts_read = create_buffer(s.device.Get(), 128 * sizeof(std::uint64_t),
                                  D3D12_HEAP_TYPE_READBACK, D3D12_RESOURCE_STATE_COPY_DEST);
        if (!s.ts_read) {
            return fail();
        }
        UINT64 frequency = 0;
        if (FAILED(s.queue->GetTimestampFrequency(&frequency)) || !frequency) {
            return fail();
        }
        s.ts_freq = frequency;
    }

    // Diagnostic floor probe: what does an empty submit + fence round trip cost?
    // Whatever remains above the real work in gemv is this, not arithmetic.
    if (const char* probe = std::getenv("ZEN_D3D12_BENCH_SUBMIT"); probe && probe[0] == '1') {
        double total = 0.0;
        constexpr int kRounds = 200;
        for (int i = 0; i < kRounds; ++i) {
            s.allocator->Reset();
            s.list->Reset(s.allocator.Get(), nullptr);
            s.list->Close();
            const auto start = std::chrono::steady_clock::now();
            ID3D12CommandList* lists[] = {s.list.Get()};
            s.queue->ExecuteCommandLists(1, lists);
            wait_gpu(s);
            total += std::chrono::duration<double, std::micro>(
                         std::chrono::steady_clock::now() - start)
                         .count();
        }
        std::cerr << "[d3d12] empty submit round trip: " << (total / kRounds) << " us" << std::endl;

        // How does the round trip scale with the number of dispatches in one
        // submission? A flat fixed cost means batching calls is the only lever.
        if (!reserve_scratch(s, 64 * 1024, 8 * 1024)) {
            return fail();
        }
        auto* probe_params = static_cast<GemvParams*>(s.params_cpu);
        probe_params->rows = 64;
        probe_params->blocks_per_row = 1;
        probe_params->rows_per_group = kRowsPerGroup;
        probe_params->reserved = 0;
        for (UINT count : {1u, 2u, 4u, 8u, 16u}) {
            double batch_total = 0.0;
            for (int i = 0; i < 50; ++i) {
                s.allocator->Reset();
                s.list->Reset(s.allocator.Get(), s.pso_gemv.Get());
                s.list->SetComputeRootSignature(s.root.Get());
                s.list->SetComputeRootConstantBufferView(0, s.params->GetGPUVirtualAddress());
                s.list->SetComputeRootShaderResourceView(1, s.xbuf->GetGPUVirtualAddress());
                s.list->SetComputeRootShaderResourceView(2, s.xbuf->GetGPUVirtualAddress());
                s.list->SetComputeRootShaderResourceView(3, s.xbuf->GetGPUVirtualAddress());
                s.list->SetComputeRootUnorderedAccessView(5, s.ybuf->GetGPUVirtualAddress());
                for (UINT d = 0; d < count; ++d) {
                    s.list->Dispatch(16, 1, 1);
                }
                s.list->Close();
                const auto start = std::chrono::steady_clock::now();
                ID3D12CommandList* lists[] = {s.list.Get()};
                s.queue->ExecuteCommandLists(1, lists);
                wait_gpu(s);
                batch_total += std::chrono::duration<double, std::micro>(
                                   std::chrono::steady_clock::now() - start)
                                   .count();
            }
            std::cerr << "[d3d12] submit round trip with " << count << " dispatches: "
                      << (batch_total / 50.0) << " us" << std::endl;
        }
    }

    // ZEN_D3D12_BENCH_BARRIER: what do the per-layer transition patterns cost in
    // isolation? The pipeline op stamps place ~163us between rope-k and the k/v
    // cache copies (a copy of 4 KB total), so each pattern gets its own fenced
    // round trip here:
    //   v0: plain copy (COMMON -> COMMON, no transitions)
    //   v1: v0 + 16 tiny dispatches writing a UAV buffer (ybuf stays UAV)
    //   v2: v1 + the pipeline's UAV->COPY_SOURCE flush on that written buffer
    //   v3: the NSR->COPY_DEST->NSR cycling used for the per-layer input staging
    // Each number is a 200-round mean of submit+wait; the empty-submit round trip
    // is re-measured so the ceiling matches this run exactly.
    if (const char* bb = std::getenv("ZEN_D3D12_BENCH_BARRIER"); bb && bb[0] == '1') {
        if (!reserve_scratch(s, 64 * 1024, 8 * 1024)) {
            return fail();
        }
        ComPtr<ID3D12Resource> csrc = create_buffer(s.device.Get(), 4096,
                                                   D3D12_HEAP_TYPE_DEFAULT,
                                                   D3D12_RESOURCE_STATE_COMMON);
        ComPtr<ID3D12Resource> cdst = create_buffer(s.device.Get(), 4096,
                                                   D3D12_HEAP_TYPE_DEFAULT,
                                                   D3D12_RESOURCE_STATE_COMMON);
        ComPtr<ID3D12Resource> ccycle = create_buffer(s.device.Get(), 4096,
                                                     D3D12_HEAP_TYPE_DEFAULT,
                                                     D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
        if (!csrc || !cdst || !ccycle) {
            return fail();
        }
        auto* par = static_cast<GemvParams*>(s.params_cpu);
        par->rows = 64;
        par->blocks_per_row = 1;
        par->rows_per_group = kRowsPerGroup;
        par->reserved = 0;

        double empty_total = 0.0;
        for (int i = 0; i < 200; ++i) {
            s.allocator->Reset();
            s.list->Reset(s.allocator.Get(), nullptr);
            s.list->Close();
            const auto st = std::chrono::steady_clock::now();
            ID3D12CommandList* lists[] = {s.list.Get()};
            s.queue->ExecuteCommandLists(1, lists);
            wait_gpu(s);
            empty_total += std::chrono::duration<double, std::micro>(
                               std::chrono::steady_clock::now() - st).count();
        }
        const double empty_us = empty_total / 200.0;

        auto rtt = [&](const auto& record) {
            double total = 0.0;
            for (int i = 0; i < 200; ++i) {
                s.allocator->Reset();
                s.list->Reset(s.allocator.Get(), s.pso_gemv.Get());
                s.list->SetComputeRootSignature(s.root.Get());
                record();
                if (FAILED(s.list->Close())) break;
                const auto st = std::chrono::steady_clock::now();
                ID3D12CommandList* lists[] = {s.list.Get()};
                s.queue->ExecuteCommandLists(1, lists);
                wait_gpu(s);
                total += std::chrono::duration<double, std::micro>(
                             std::chrono::steady_clock::now() - st).count();
            }
            return total / 200.0;
        };
        auto dummy16 = [&] {
            s.list->SetPipelineState(s.pso_gemv.Get());
            s.list->SetComputeRootConstantBufferView(0, s.params->GetGPUVirtualAddress());
            s.list->SetComputeRootShaderResourceView(1, s.xbuf->GetGPUVirtualAddress());
            s.list->SetComputeRootShaderResourceView(2, s.xbuf->GetGPUVirtualAddress());
            s.list->SetComputeRootShaderResourceView(3, s.xbuf->GetGPUVirtualAddress());
            s.list->SetComputeRootUnorderedAccessView(5, s.ybuf->GetGPUVirtualAddress());
            for (UINT d = 0; d < 16; ++d) {
                s.list->Dispatch(16, 1, 1);
            }
        };

        const double v0 = rtt([&] {
            s.list->CopyBufferRegion(cdst.Get(), 0, csrc.Get(), 0, 4096);
        });
        const double v1 = rtt([&] {
            dummy16();
            s.list->CopyBufferRegion(cdst.Get(), 0, csrc.Get(), 0, 4096);
        });
        const double v2 = rtt([&] {
            dummy16();
            transition_on(s.list.Get(), s.ybuf.Get(),
                          D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                          D3D12_RESOURCE_STATE_COPY_SOURCE);
            s.list->CopyBufferRegion(cdst.Get(), 0, s.ybuf.Get(), 0, 4096);
            transition_on(s.list.Get(), s.ybuf.Get(),
                          D3D12_RESOURCE_STATE_COPY_SOURCE,
                          D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
        });
        const double v3 = rtt([&] {
            transition_on(s.list.Get(), ccycle.Get(),
                          D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
                          D3D12_RESOURCE_STATE_COPY_DEST);
            s.list->CopyBufferRegion(ccycle.Get(), 0, csrc.Get(), 0, 4096);
            transition_on(s.list.Get(), ccycle.Get(),
                          D3D12_RESOURCE_STATE_COPY_DEST,
                          D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
        });
        // Large-destination variants: the pipeline's k/v cache append copies
        // into 256 MB cache buffers, while the per-layer input copies into an
        // 8 KB buffer show no bubble at all. Size of the destination is the
        // remaining discriminator; v4/v5/v6/v9 separate barrier-on-big vs
        // copy-into-big vs per-copy marginal cost.
        const std::uint64_t big_bytes = 256ull * 1024 * 1024;
        ComPtr<ID3D12Resource> big_nsr = create_buffer(s.device.Get(), big_bytes,
                                                      D3D12_HEAP_TYPE_DEFAULT,
                                                      D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
        ComPtr<ID3D12Resource> big_cmn = create_buffer(s.device.Get(), big_bytes,
                                                      D3D12_HEAP_TYPE_DEFAULT,
                                                      D3D12_RESOURCE_STATE_COMMON);
        if (!big_nsr || !big_cmn) {
            return fail();
        }
        const double v4 = rtt([&] { // cache-append pattern: cycle big NSR + 2 KB copy
            transition_on(s.list.Get(), big_nsr.Get(),
                          D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
                          D3D12_RESOURCE_STATE_COPY_DEST);
            s.list->CopyBufferRegion(big_nsr.Get(), 0, csrc.Get(), 0, 2048);
            transition_on(s.list.Get(), big_nsr.Get(),
                          D3D12_RESOURCE_STATE_COPY_DEST,
                          D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
        });
        const double v5 = rtt([&] { // copy into a big COMMON buffer, no transitions
            s.list->CopyBufferRegion(big_cmn.Get(), 0, csrc.Get(), 0, 2048);
        });
        const double v6 = rtt([&] { // barrier-only on the big NSR buffer
            transition_on(s.list.Get(), big_nsr.Get(),
                          D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
                          D3D12_RESOURCE_STATE_COPY_DEST);
            transition_on(s.list.Get(), big_nsr.Get(),
                          D3D12_RESOURCE_STATE_COPY_DEST,
                          D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
        });
        const double v9 = rtt([&] { // 16 copies: is the cost per copy or per submit?
            for (UINT d = 0; d < 16; ++d) {
                s.list->CopyBufferRegion(cdst.Get(), (d % 8) * 512, csrc.Get(), 0, 512);
            }
        });
        std::cerr << "[d3d12] barrier bench: empty=" << empty_us
                  << " v0_copy=" << v0
                  << " v1_copy+16disp=" << v1
                  << " v2_copy+16disp+UA_flush=" << v2
                  << " v3_nsr_cycle=" << v3
                  << " v4_big_cycle+copy=" << v4
                  << " v5_big_copy=" << v5
                  << " v6_big_cycle=" << v6
                  << " v9_16copies=" << v9 << std::endl;

        // Dependent-kernel-chain test: the pipeline stamps show a ~150us
        // per-layer stall that floats between adjacent op buckets, which is the
        // signature of a fixed cost per dependent write->read kernel boundary.
        // This variant chains 16 dependent dispatches with the exact production
        // pattern (dispatch writes ybuf, UA->NPSR->UA barriers between them).
        // Per-boundary cost = (result - empty - work) / boundaries.
        const double dep = rtt([&] {
            s.list->SetPipelineState(s.pso_gemv.Get());
            s.list->SetComputeRootConstantBufferView(0, s.params->GetGPUVirtualAddress());
            s.list->SetComputeRootShaderResourceView(1, s.xbuf->GetGPUVirtualAddress());
            s.list->SetComputeRootShaderResourceView(2, s.xbuf->GetGPUVirtualAddress());
            s.list->SetComputeRootShaderResourceView(3, s.xbuf->GetGPUVirtualAddress());
            s.list->SetComputeRootUnorderedAccessView(5, s.ybuf->GetGPUVirtualAddress());
            for (UINT d = 0; d < 16; ++d) {
                s.list->Dispatch(4, 1, 1);
                transition(s, s.ybuf.Get(), D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                           D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
                transition(s, s.ybuf.Get(), D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
                           D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
            }
        });
        const double dep8 = rtt([&] {
            s.list->SetPipelineState(s.pso_gemv.Get());
            s.list->SetComputeRootConstantBufferView(0, s.params->GetGPUVirtualAddress());
            s.list->SetComputeRootShaderResourceView(1, s.xbuf->GetGPUVirtualAddress());
            s.list->SetComputeRootShaderResourceView(2, s.xbuf->GetGPUVirtualAddress());
            s.list->SetComputeRootShaderResourceView(3, s.xbuf->GetGPUVirtualAddress());
            s.list->SetComputeRootUnorderedAccessView(5, s.ybuf->GetGPUVirtualAddress());
            for (UINT d = 0; d < 8; ++d) {
                s.list->Dispatch(4, 1, 1);
                transition(s, s.ybuf.Get(), D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                           D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
                transition(s, s.ybuf.Get(), D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
                           D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
            }
        });
        std::cerr << "[d3d12] dependent chain: 16-link=" << dep
                  << " 8-link=" << dep8
                  << " (~" << (dep - dep8) << " us per extra 8 links)" << std::endl;
    }

    // ZEN_D3D12_BENCH_GPUTS: are the GPU timestamps trustworthy? Production brackets
    // only the Dispatch, and on prefill it reports ~5us per call while the CPU blocks
    // 11.35ms on the same fence - four orders of magnitude apart (F-19). Dispatch N
    // times inside one list, timestamp them exactly as production does, and compare the
    // reported GPU time against the fence round trip. If the stamp does not scale with N
    // it is unusable, and so is every conclusion drawn from gpu_us.
    if (const char* gputs = std::getenv("ZEN_D3D12_BENCH_GPUTS"); gputs && gputs[0] == '1') {
        if (s.ts_heap && s.ts_read && reserve_scratch(s, 64 * 1024, 8 * 1024)) {
            auto* probe_params = static_cast<GemvParams*>(s.params_cpu);
            probe_params->rows = 64;
            probe_params->blocks_per_row = 1;
            probe_params->rows_per_group = kRowsPerGroup;
            probe_params->reserved = 0;
            for (UINT count : {1u, 32u, 256u, 1024u}) {
                double fence_total = 0.0;
                double stamp_total = 0.0;
                int stamp_samples = 0;
                constexpr int kRounds = 16;
                for (int r = 0; r < kRounds; ++r) {
                    s.allocator->Reset();
                    s.list->Reset(s.allocator.Get(), s.pso_gemv.Get());
                    s.list->SetComputeRootSignature(s.root.Get());
                    s.list->SetComputeRootConstantBufferView(0, s.params->GetGPUVirtualAddress());
                    s.list->SetComputeRootShaderResourceView(1, s.xbuf->GetGPUVirtualAddress());
                    s.list->SetComputeRootShaderResourceView(2, s.xbuf->GetGPUVirtualAddress());
                    s.list->SetComputeRootShaderResourceView(3, s.xbuf->GetGPUVirtualAddress());
                    s.list->SetComputeRootUnorderedAccessView(5, s.ybuf->GetGPUVirtualAddress());
                    s.list->EndQuery(s.ts_heap.Get(), D3D12_QUERY_TYPE_TIMESTAMP, 0);
                    for (UINT d = 0; d < count; ++d) {
                        s.list->Dispatch(16, 1, 1);
                    }
                    s.list->EndQuery(s.ts_heap.Get(), D3D12_QUERY_TYPE_TIMESTAMP, 1);
                    s.list->ResolveQueryData(s.ts_heap.Get(), D3D12_QUERY_TYPE_TIMESTAMP, 0, 2,
                                             s.ts_read.Get(), 0);
                    s.list->Close();

                    const auto start = std::chrono::steady_clock::now();
                    ID3D12CommandList* lists[] = {s.list.Get()};
                    s.queue->ExecuteCommandLists(1, lists);
                    wait_gpu(s);
                    fence_total += std::chrono::duration<double, std::micro>(
                                       std::chrono::steady_clock::now() - start)
                                       .count();

                    void* mapped = nullptr;
                    const D3D12_RANGE range{0, 2 * sizeof(std::uint64_t)};
                    if (SUCCEEDED(s.ts_read->Map(0, &range, &mapped))) {
                        const auto* stamps = static_cast<const std::uint64_t*>(mapped);
                        if (stamps[1] > stamps[0]) {
                            stamp_total += static_cast<double>(stamps[1] - stamps[0]) *
                                           1000000.0 / static_cast<double>(s.ts_freq);
                            ++stamp_samples;
                        }
                        const D3D12_RANGE none{0, 0};
                        s.ts_read->Unmap(0, &none);
                    }
                }
                std::cerr << "[d3d12] " << count << " dispatches: gpu_stamp="
                          << (stamp_samples ? stamp_total / stamp_samples : -1.0)
                          << " us, fence=" << (fence_total / kRounds) << " us, samples="
                          << stamp_samples << "/" << kRounds << std::endl;
            }
        }
    }

    // Does an idle gap between submissions make the next one expensive? The real path
    // pays 265us of fence wait per list while an isolated one costs 82us; the CPU does
    // attention between submissions, so the GPU gets to fall asleep in between. If
    // retire latency tracks the gap, this is clock/power wake latency, and no amount
    // of command-list batching removes it - only keeping the GPU busy does.
    if (const char* idle = std::getenv("ZEN_D3D12_BENCH_IDLE"); idle && idle[0] == '1') {
        if (reserve_scratch(s, 64 * 1024, 8 * 1024)) {
            auto* probe_params = static_cast<GemvParams*>(s.params_cpu);
            probe_params->rows = 64;
            probe_params->blocks_per_row = 1;
            probe_params->rows_per_group = kRowsPerGroup;
            probe_params->reserved = 0;
            LARGE_INTEGER perf_freq{};
            QueryPerformanceFrequency(&perf_freq);
            auto spin_us = [&](double us) {
                LARGE_INTEGER t0{}, t1{};
                QueryPerformanceCounter(&t0);
                for (;;) {
                    QueryPerformanceCounter(&t1);
                    const double elapsed = static_cast<double>(t1.QuadPart - t0.QuadPart) *
                                           1000000.0 / static_cast<double>(perf_freq.QuadPart);
                    if (elapsed >= us) {
                        break;
                    }
                    _mm_pause();
                }
            };
            for (double gap : {0.0, 25.0, 50.0, 100.0, 250.0, 500.0, 1000.0}) {
                double total = 0.0;
                constexpr int kRounds = 60;
                for (int i = 0; i < kRounds; ++i) {
                    s.allocator->Reset();
                    s.list->Reset(s.allocator.Get(), s.pso_gemv.Get());
                    s.list->SetComputeRootSignature(s.root.Get());
                    s.list->SetComputeRootConstantBufferView(0, s.params->GetGPUVirtualAddress());
                    s.list->SetComputeRootShaderResourceView(1, s.xbuf->GetGPUVirtualAddress());
                    s.list->SetComputeRootShaderResourceView(2, s.xbuf->GetGPUVirtualAddress());
                    s.list->SetComputeRootShaderResourceView(3, s.xbuf->GetGPUVirtualAddress());
                    s.list->SetComputeRootUnorderedAccessView(5, s.ybuf->GetGPUVirtualAddress());
                    for (UINT d = 0; d < 4; ++d) {
                        s.list->Dispatch(16, 1, 1);
                    }
                    s.list->Close();
                    if (gap > 0.0) {
                        spin_us(gap);  // let the GPU fall idle between submissions
                    }
                    const auto start = std::chrono::steady_clock::now();
                    ID3D12CommandList* lists[] = {s.list.Get()};
                    s.queue->ExecuteCommandLists(1, lists);
                    wait_gpu(s);
                    total += std::chrono::duration<double, std::micro>(
                                 std::chrono::steady_clock::now() - start)
                                 .count();
                }
                std::cerr << "[d3d12] retire latency after " << gap << " us idle gap: "
                          << (total / kRounds) << " us" << std::endl;
            }
        }
    }

    // Is the per-submission cost a drain/empty-queue effect? Submit many lists
    // back-to-back without waiting, then wait once at the end.
    if (const char* pipe = std::getenv("ZEN_D3D12_BENCH_PIPE"); pipe && pipe[0] == '1') {
        if (reserve_scratch(s, 64 * 1024, 8 * 1024)) {
            auto* probe_params = static_cast<GemvParams*>(s.params_cpu);
            probe_params->rows = 64;
            probe_params->blocks_per_row = 1;
            probe_params->rows_per_group = kRowsPerGroup;
            probe_params->reserved = 0;
            constexpr int kLists = 64;
            s.allocator->Reset();
            const auto start = std::chrono::steady_clock::now();
            for (int i = 0; i < kLists; ++i) {
                s.list->Reset(s.allocator.Get(), s.pso_gemv.Get());
                s.list->SetComputeRootSignature(s.root.Get());
                s.list->SetComputeRootConstantBufferView(0, s.params->GetGPUVirtualAddress());
                s.list->SetComputeRootShaderResourceView(1, s.xbuf->GetGPUVirtualAddress());
                s.list->SetComputeRootShaderResourceView(2, s.xbuf->GetGPUVirtualAddress());
                s.list->SetComputeRootShaderResourceView(3, s.xbuf->GetGPUVirtualAddress());
                s.list->SetComputeRootUnorderedAccessView(5, s.ybuf->GetGPUVirtualAddress());
                s.list->Dispatch(16, 1, 1);
                s.list->Close();
                ID3D12CommandList* lists[] = {s.list.Get()};
                s.queue->ExecuteCommandLists(1, lists);
            }
            wait_gpu(s);
            const double per_list = std::chrono::duration<double, std::micro>(
                                        std::chrono::steady_clock::now() - start)
                                        .count() / kLists;
            std::cerr << "[d3d12] pipelined submit, no wait between: " << per_list << " us/list"
                      << std::endl;
        }
    }

    s.ready = true;
    return true;
}

bool reserve_scratch(State& s, std::size_t x_bytes, std::size_t y_bytes) {
    if (x_bytes > s.x_cap) {
        if (s.trace && s.xbuf) {
            std::printf("[d3d12] retire va=0x%llx bytes=%llu (xbuf scratch)\n",
                        static_cast<unsigned long long>(s.xbuf->GetGPUVirtualAddress()),
                        static_cast<unsigned long long>(s.x_cap));
            std::fflush(stdout);
        }
        retire(s, s.xbuf);
        s.xbuf = create_buffer(s.device.Get(), x_bytes, upload_heap_type(),
                               upload_heap_state());
        if (!s.xbuf || FAILED(s.xbuf->Map(0, nullptr, &s.x_cpu))) {
            s.x_cap = 0;
            return false;
        }
        s.x_cap = x_bytes;
    }
    if (y_bytes > s.y_cap) {
        // New scratch: whatever was resident in the old ybuf is gone.
        s.prefill_resident = false;
        s.prefill_host_valid = true;
        if (s.trace && s.ybuf) {
            std::printf("[d3d12] retire va=0x%llx bytes=%llu (ybuf scratch)\n",
                        static_cast<unsigned long long>(s.ybuf->GetGPUVirtualAddress()),
                        static_cast<unsigned long long>(s.y_cap));
            std::fflush(stdout);
        }
        retire(s, s.ybuf);
        retire(s, s.yread);
        s.ybuf = create_buffer(s.device.Get(), y_bytes, D3D12_HEAP_TYPE_DEFAULT,
                               D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                               D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS);
        s.yread = create_buffer(s.device.Get(), y_bytes, D3D12_HEAP_TYPE_READBACK,
                                D3D12_RESOURCE_STATE_COPY_DEST);
        if (!s.ybuf || !s.yread) {
            s.y_cap = 0;
            return false;
        }
        s.y_cap = y_bytes;
    }
    return true;
}

// DirectStorage file measurements live in dstorage_loader.cpp and are never used by
// upload_weights(): its source remains the mapped model file.

// Upload a Q8_0 matrix, repacking every 34-byte block into an aligned quant stream
// plus a separate fp32 scale stream.
bool upload_weights(State& s, const std::uint8_t* weights, std::size_t rows,
                    std::size_t columns, WeightEntry& entry) {
    const auto upload_start = std::chrono::steady_clock::now();
    const std::size_t blocks_per_row = (columns + kElemsPerBlock - 1) / kElemsPerBlock;
    const std::size_t row_bytes = blocks_per_row * kRawBlockBytes;
    const std::uint64_t quant_bytes =
        static_cast<std::uint64_t>(rows) * blocks_per_row * kElemsPerBlock;
    const std::uint64_t scale_bytes = static_cast<std::uint64_t>(rows) * blocks_per_row * sizeof(float);

    // The budget is the live local one (see residency_budget), not 80% of the heap: on
    // a machine where another application already holds VRAM, admitting up to the heap
    // size would put these buffers in memory the driver then has to page out.
    if (const std::uint64_t budget = residency_budget(s)) {
        const std::uint64_t incoming = quant_bytes + scale_bytes;
        if (incoming > budget) {
            ++s.stats.residency_rejections;
            if (s.trace) {
                std::printf("[d3d12] residency REJECT: tensor=%llu MB exceeds budget=%llu MB; "
                            "caller falls back to CPU\n",
                            static_cast<unsigned long long>(incoming >> 20),
                            static_cast<unsigned long long>(budget >> 20));
                std::fflush(stdout);
            }
            return false;
        }
        if (residency_would_exceed(s.weight_bytes, incoming, budget)) {
            if (s.trace) {
                std::printf("[d3d12] residency CLEAR: model=%llu MB need=%llu MB budget=%llu MB "
                            "(local_budget=%llu MB in_use=%llu MB) entries=%zu\n",
                            static_cast<unsigned long long>(s.weight_bytes >> 20),
                            static_cast<unsigned long long>((quant_bytes + scale_bytes) >> 20),
                            static_cast<unsigned long long>(budget >> 20),
                            static_cast<unsigned long long>(s.adapter.local_budget >> 20),
                            static_cast<unsigned long long>(s.adapter.local_usage >> 20),
                            s.weights.size());
                std::fflush(stdout);
            }
            // Counted before the clear: every budget-forced eviction is one full
            // re-upload of everything the next layer needs, which is the cost this
            // counter exists to make visible.
            ++s.stats.residency_clears;
            clear_residency(s);  // log regrowth after evicting per-tensor and fused weights
        }
        if (quant_bytes + scale_bytes > budget) {
            return false;
        }
    }

    // Layout of the single buffer this tensor needs: [quants | 256B pad | scales].
    const std::uint64_t scale_offset = (quant_bytes + 255u) & ~static_cast<std::uint64_t>(255u);
    const std::uint64_t needed = scale_offset + scale_bytes;

    entry.quants = create_buffer(s.device.Get(), needed, D3D12_HEAP_TYPE_DEFAULT,
                                 D3D12_RESOURCE_STATE_COPY_DEST);
    if (!entry.quants) {
        return false;
    }
    entry.scales_va = entry.quants->GetGPUVirtualAddress() + scale_offset;

    // One staging buffer, reused for every tensor and kept for the life of the
    // backend. Allocating fresh system pages per tensor cost more than the
    // transfers themselves: ~1.3 GB of first-touch faults across 112 uploads.
    if (needed > s.stage_cap) {
        const auto stage_start = std::chrono::steady_clock::now();
        retire(s, s.stage);
        s.stage_cpu = nullptr;
        s.stage = create_buffer(s.device.Get(), needed, upload_heap_type(),
                                upload_heap_state());
        if (!s.stage || FAILED(s.stage->Map(0, nullptr, &s.stage_cpu))) {
            s.stage_cap = 0;
            return false;
        }
        s.stage_cap = needed;
        // Only the growth events count here: the first one includes the initial map.
        s.stats.stage_us += static_cast<std::uint64_t>(
            std::chrono::duration_cast<std::chrono::microseconds>(
                std::chrono::steady_clock::now() - stage_start)
                .count());
    }

    auto* q_dst = static_cast<std::uint8_t*>(s.stage_cpu);
    auto* s_dst =
        reinterpret_cast<float*>(static_cast<std::uint8_t*>(s.stage_cpu) + scale_offset);

    // Everything from entry to here is committed-resource creation and staging-buffer
    // growth. upload_ms spans all of it, so without this split that cost hides behind
    // the repack and transfer timers and looks like slow PCIe.
    s.stats.alloc_us += static_cast<std::uint64_t>(
        std::chrono::duration_cast<std::chrono::microseconds>(
            std::chrono::steady_clock::now() - upload_start)
            .count());

    const auto repack_start = std::chrono::steady_clock::now();
    detail::repack_q8_0(weights, rows, blocks_per_row, q_dst, s_dst);
    s.stats.repack_us += static_cast<std::uint64_t>(
        std::chrono::duration_cast<std::chrono::microseconds>(std::chrono::steady_clock::now() -
                                                              repack_start)
            .count());
    const auto transfer_start = std::chrono::steady_clock::now();
    (void)row_bytes;

    s.allocator->Reset();
    s.list->Reset(s.allocator.Get(), nullptr);

    // One copy: the staging buffer already carries [quants | pad | scales], so both
    // regions move in a single transfer. The resource is still in COPY_DEST here and
    // only afterwards may it take the shader-readable state the root SRVs require.
    s.list->CopyBufferRegion(entry.quants.Get(), 0, s.stage.Get(), 0, needed);

    D3D12_RESOURCE_BARRIER back{};
    back.Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
    back.Transition.pResource = entry.quants.Get();
    back.Transition.StateBefore = D3D12_RESOURCE_STATE_COPY_DEST;
    back.Transition.StateAfter = D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE;
    back.Transition.Subresource = D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES;
    s.list->ResourceBarrier(1, &back);

    s.list->Close();
    ID3D12CommandList* lists[] = {s.list.Get()};
    ++s.stats.submits;
    s.queue->ExecuteCommandLists(1, lists);
    if (!wait_gpu(s)) {
        return false;
    }

    s.stats.transfer_us += static_cast<std::uint64_t>(
        std::chrono::duration_cast<std::chrono::microseconds>(std::chrono::steady_clock::now() -
                                                              transfer_start)
            .count());
    s.weight_bytes += needed;
    note_residency(s);
    s.stats.upload_bytes += needed;
    s.stats.upload_us += static_cast<std::uint64_t>(
        std::chrono::duration_cast<std::chrono::microseconds>(std::chrono::steady_clock::now() -
                                                              upload_start)
            .count());
    s.stats.weight_bytes = s.weight_bytes;
    entry.rows = rows;
    entry.columns = columns;
    return true;
}

WeightEntry* lookup_weights(State& s, const std::uint8_t* weights, std::size_t rows,
                            std::size_t columns) {
    auto it = s.weights.find(weights);
    if (it != s.weights.end() && it->second.rows == rows && it->second.columns == columns && it->second.kind == 0) {
        // NOTE: this trusts the caller to keep the bytes behind `weights` unchanged
        // while they are resident. A pointer is not a lifetime: once the caller frees
        // or rewrites that buffer, this address may describe a different tensor, and
        // the hit below would silently serve the old one. release_q8_0_weights() is the
        // contract that covers it (the same one release_kquant_weights() provides).
        return &it->second;
    }
    // A different shape at the same address means the loader reused the storage;
    // drop the stale residency before uploading the new layout.
    if (it != s.weights.end()) {
        // One buffer now holds both regions, so the removal must subtract its full
        // width - exactly what upload_weights adds below - or the residency accounting
        // drifts by the 256B pad on every stale-shape replacement.
        s.weight_bytes -= it->second.quants->GetDesc().Width;
        s.weights.erase(it);
    }
    WeightEntry entry;
    if (!upload_weights(s, weights, rows, columns, entry)) {
        return nullptr;
    }
    auto& slot = s.weights[weights];
    slot = std::move(entry);
    return &slot;
}

// Keep GGML K-quants in their original byte layout in VRAM. They share the
// residency budget and eviction map with Q8, but carry a distinct layout tag.
// (Q1_0 and Q6_K use the same path: kind 1/6, blocks zero-padded to 24/216B
// so shader loads stay 4-byte aligned.)
WeightEntry* lookup_kquant_weights(State& s, const std::uint8_t* weights,
                                  std::size_t rows, std::size_t columns, unsigned kind) {
    auto it = s.weights.find(weights);
    if (it != s.weights.end() && it->second.rows == rows &&
        it->second.columns == columns && it->second.kind == kind) return &it->second;
    if (it != s.weights.end()) {
        s.weight_bytes -= it->second.quants->GetDesc().Width;
        s.weights.erase(it);
    }
    // The public entry has already checked all products and shader address bounds.
    const std::size_t block_elems = (kind == 1u) ? 128u : 256u;
    const std::size_t block_bytes = (kind == 1u) ? 24u : ((kind == 6u) ? 216u : ((kind == 5u) ? 176u : 144u));
    const std::size_t bytes = rows * (columns / block_elems) * block_bytes;
    if (const std::uint64_t budget = residency_budget(s)) {
        if (bytes > budget) {
            ++s.stats.residency_rejections;
            if (s.trace) {
                std::printf("[d3d12] residency REJECT: K-quant tensor=%llu MB exceeds budget=%llu MB; "
                            "caller falls back to CPU\n",
                            static_cast<unsigned long long>(bytes >> 20),
                            static_cast<unsigned long long>(budget >> 20));
                std::fflush(stdout);
            }
            return nullptr;
        }
        if (residency_would_exceed(s.weight_bytes, bytes, budget)) {
            // Counted before the clear: every budget-forced eviction is one full
            // re-upload of everything the next layer needs, which is the cost this
            // counter exists to make visible.
            ++s.stats.residency_clears;
            clear_residency(s);  // log regrowth after evicting per-tensor and fused weights
        }
    }
    WeightEntry entry;
    entry.quants = create_buffer(s.device.Get(), bytes, D3D12_HEAP_TYPE_DEFAULT,
                                 D3D12_RESOURCE_STATE_COPY_DEST);
    if (!entry.quants) return nullptr;
    if (bytes > s.stage_cap) {
        retire(s, s.stage); s.stage_cpu = nullptr; s.stage_cap = 0;
        s.stage = create_buffer(s.device.Get(), bytes, upload_heap_type(), upload_heap_state());
        if (!s.stage || FAILED(s.stage->Map(0, nullptr, &s.stage_cpu))) return nullptr;
        s.stage_cap = bytes;
    }
    if (kind == 1u || kind == 6u) {
        // Padded layout: each raw block copied into zero-padded slot.
        const std::size_t raw = (kind == 1u) ? 18u : 210u;
        const std::size_t per_row = columns / block_elems;
        auto* dst = static_cast<std::uint8_t*>(s.stage_cpu);
        for (std::size_t i = 0; i < rows * per_row; ++i) {
            std::memcpy(dst + i * block_bytes, weights + i * raw, raw);
            std::memset(dst + i * block_bytes + raw, 0, block_bytes - raw);
        }
    }else{
        std::memcpy(s.stage_cpu, weights, bytes);
    }
    if (FAILED(s.allocator->Reset()) || FAILED(s.list->Reset(s.allocator.Get(), nullptr))) return nullptr;
    s.list->CopyBufferRegion(entry.quants.Get(), 0, s.stage.Get(), 0, bytes);
    D3D12_RESOURCE_BARRIER barrier{};
    barrier.Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
    barrier.Transition.pResource = entry.quants.Get();
    barrier.Transition.Subresource = D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES;
    barrier.Transition.StateBefore = D3D12_RESOURCE_STATE_COPY_DEST;
    barrier.Transition.StateAfter = D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE;
    s.list->ResourceBarrier(1, &barrier);
    if (FAILED(s.list->Close()) || !execute_and_wait(s)) return nullptr;
    entry.rows=rows; entry.columns=columns; entry.kind=kind;
    s.weight_bytes += bytes; note_residency(s);
    s.stats.weight_bytes = s.weight_bytes; s.stats.upload_bytes += bytes;
    auto& slot=s.weights[weights]; slot=std::move(entry);
    return &slot;
}

// One shader handles both decode (T=1) and tiled prefill. Output is always
// read back: this API returns host data even when NO_READBACK benchmarking is set.
bool gemm_kquant_locked(State& s, const std::uint8_t* weights, const float* input,
                         float* output, std::size_t tokens, std::size_t rows,
                         std::size_t columns, unsigned kind) {
    ID3D12PipelineState* pso_raw = (kind == 1u) ? s.pso_gemm_q1_0.Get() : ((kind == 6u) ? s.pso_gemm_q6_k.Get() : s.pso_gemm_q4k.Get());
    if (!pso_raw) return false;
    const std::size_t block_elems = (kind == 1u) ? 128u : 256u;
    WeightEntry* entry=lookup_kquant_weights(s,weights,rows,columns,kind);
    if (!entry) return false;
    const std::size_t x_bytes=tokens*columns*sizeof(float), y_bytes=tokens*rows*sizeof(float);
    if (!reserve_scratch(s,x_bytes,y_bytes)) return false;
    std::memcpy(s.x_cpu,input,x_bytes);
    auto* p=static_cast<GemmParams*>(s.params_cpu);
    p->rows=static_cast<std::uint32_t>(rows);
    p->blocks_per_row=static_cast<std::uint32_t>(columns/block_elems);
    p->token_count=static_cast<std::uint32_t>(tokens);
    p->tokens_per_tile=(kind==5u)?1u:0u; // shader field is_q5
    if (FAILED(s.allocator->Reset()) || FAILED(s.list->Reset(s.allocator.Get(),pso_raw))) return false;
    s.list->SetComputeRootSignature(s.root.Get());
    s.list->SetComputeRootConstantBufferView(0,s.params->GetGPUVirtualAddress());
    s.list->SetComputeRootShaderResourceView(1,entry->quants->GetGPUVirtualAddress());
    s.list->SetComputeRootShaderResourceView(2,s.xbuf->GetGPUVirtualAddress());
    s.list->SetComputeRootShaderResourceView(3,s.xbuf->GetGPUVirtualAddress());
    s.list->SetComputeRootShaderResourceView(4,s.xbuf->GetGPUVirtualAddress());
    s.list->SetComputeRootUnorderedAccessView(5,s.ybuf->GetGPUVirtualAddress());
    s.list->Dispatch(static_cast<UINT>((rows+7)/8),static_cast<UINT>((tokens+3)/4),1);
    D3D12_RESOURCE_BARRIER barrier{};
    barrier.Type=D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
    barrier.Transition.pResource=s.ybuf.Get();
    barrier.Transition.Subresource=D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES;
    barrier.Transition.StateBefore=D3D12_RESOURCE_STATE_UNORDERED_ACCESS;
    barrier.Transition.StateAfter=D3D12_RESOURCE_STATE_COPY_SOURCE;
    s.list->ResourceBarrier(1,&barrier);
    s.list->CopyBufferRegion(s.yread.Get(),0,s.ybuf.Get(),0,y_bytes);
    barrier.Transition.StateBefore=D3D12_RESOURCE_STATE_COPY_SOURCE;
    barrier.Transition.StateAfter=D3D12_RESOURCE_STATE_UNORDERED_ACCESS;
    s.list->ResourceBarrier(1,&barrier);
    if (FAILED(s.list->Close()) || !execute_and_wait(s)) return false;
    void* mapped=nullptr; const D3D12_RANGE read_range{0,y_bytes};
    if (FAILED(s.yread->Map(0,&read_range,&mapped))) return false;
    std::memcpy(output,mapped,y_bytes);
    const D3D12_RANGE no_write{0,0}; s.yread->Unmap(0,&no_write);
    ++s.stats.dispatches;
    return true;
}

FusedMat* ensure_fused_mat(
    State& s, const std::uint8_t* key, std::size_t columns,
    const std::vector<std::pair<const std::uint8_t*, std::size_t>>& parts) {
    auto cached = s.fused_mats.find(key);
    if (cached != s.fused_mats.end()) return &cached->second;

    if (columns % kElemsPerBlock) return nullptr;
    const std::size_t blocks_per_row = columns / kElemsPerBlock;
    std::uint64_t qbytes = 0;
    std::size_t rows = 0;
    for (const auto& [w, r] : parts) {
        qbytes += static_cast<std::uint64_t>(r) * blocks_per_row * 32;
        rows += r;
        for (const auto& [w2, r2] : parts) {
            if (w2 == w && r2 != r) return nullptr; // address reused with new shape
        }
    }
    const std::uint64_t scale_bytes =
        static_cast<std::uint64_t>(rows) * blocks_per_row * sizeof(float);
    const std::uint64_t scale_offset = (qbytes + 255u) & ~static_cast<std::uint64_t>(255u);
    const std::uint64_t total = scale_offset + scale_bytes;

    // A merged matrix is VRAM residency like any other, and it is built on the hot path
    // where a paging stall would be paid by every later token, so it takes the same
    // budget rule. Returning null sends the caller back to the per-op weights.
    if (const std::uint64_t budget = residency_budget(s)) {
        if (s.weight_bytes + total > budget) {
            ++s.stats.fused_mat_budget_skips;  // caller falls back to the per-op weights
            return nullptr;
        }
    }

    FusedMat mk;
    mk.rows = rows;
    mk.cols = columns;
    mk.quants = create_buffer(s.device.Get(), total, D3D12_HEAP_TYPE_DEFAULT,
                              D3D12_RESOURCE_STATE_COPY_DEST);
    if (!mk.quants) return nullptr;
    mk.scales_va = mk.quants->GetGPUVirtualAddress() + scale_offset;

    // One build list for every part: source bytes sit in the registry buffers the
    // per-op path also reads, so each takes a COPY_SOURCE cycle, one quant copy
    // and one scale copy into its concatenated offset. No CPU repack, no second
    // PCIe pass, and the per-op path never observes the state changes.
    if (FAILED(s.allocator->Reset())) return nullptr;
    if (FAILED(s.list->Reset(s.allocator.Get(), nullptr))) return nullptr;
    std::uint64_t row_off = 0;
    for (const auto& [w, r] : parts) {
        WeightEntry* e = lookup_weights(s, w, r, columns);
        if (!e || !e->quants) return nullptr;
        const std::uint64_t part_q =
            static_cast<std::uint64_t>(r) * blocks_per_row * 32;
        const std::uint64_t part_s =
            static_cast<std::uint64_t>(r) * blocks_per_row * sizeof(float);
        transition_on(s.list.Get(), e->quants.Get(),
                      D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
                      D3D12_RESOURCE_STATE_COPY_SOURCE);
        s.list->CopyBufferRegion(mk.quants.Get(),
                                 row_off * blocks_per_row * 32,
                                 e->quants.Get(), 0, part_q);
        s.list->CopyBufferRegion(mk.quants.Get(),
                                 scale_offset + row_off * blocks_per_row * sizeof(float),
                                 e->quants.Get(),
                                 e->scales_va - e->quants->GetGPUVirtualAddress(),
                                 part_s);
        transition_on(s.list.Get(), e->quants.Get(),
                      D3D12_RESOURCE_STATE_COPY_SOURCE,
                      D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
        row_off += r;
    }
    transition_on(s.list.Get(), mk.quants.Get(),
                  D3D12_RESOURCE_STATE_COPY_DEST,
                  D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
    if (FAILED(s.list->Close())) return nullptr;
    ID3D12CommandList* build_lists[] = {s.list.Get()};
    s.stats.submits++;
    s.queue->ExecuteCommandLists(1, build_lists);
    if (!wait_gpu(s)) return nullptr;

    s.weight_bytes += total;
    note_residency(s);
    s.stats.weight_bytes = s.weight_bytes;
    auto& slot = s.fused_mats[key];
    slot = std::move(mk);
    return &slot;
}

bool gemv_batch_locked(State& s, const float* x, const GemvTask* tasks, std::size_t count) {
    s.current_comp = Comp::Projections;
    if (count == 0 || count > kMaxBatch) {
        return false;
    }
    const std::size_t cols = tasks[0].columns;
    if (cols % kElemsPerBlock != 0) {
        return false;
    }
    std::size_t total_rows = 0;
    for (std::size_t i = 0; i < count; ++i) {
        if (tasks[i].columns != cols) {
            return false;
        }
        total_rows += tasks[i].rows;
    }

    // Refcounted copies, not WeightEntry*: a later lookup_weights() inside this same
    // batch can hit the VRAM budget and clear the residency cache, which would free an
    // entry we have not bound yet (F-09).
    ComPtr<ID3D12Resource> quants[kMaxBatch];
    std::uint64_t scales[kMaxBatch];
    for (std::size_t i = 0; i < count; ++i) {
        WeightEntry* entry = lookup_weights(s, tasks[i].weights, tasks[i].rows, tasks[i].columns);
        if (!entry) {
            return false;
        }
        quants[i] = entry->quants;
        scales[i] = entry->scales_va;
    }

    // Outputs are packed back-to-back in the shared UAV buffer at 256-byte offsets,
    // which is what a root UAV descriptor requires.
    std::uint64_t offsets[kMaxBatch];
    std::uint64_t span = 0;
    for (std::size_t i = 0; i < count; ++i) {
        offsets[i] = span;
        span = (span + tasks[i].rows * sizeof(float) + 255u) & ~static_cast<std::uint64_t>(255u);
    }

    // One input slot per task (256-byte aligned, as a root SRV requires), so a single
    // submission can run tasks whose input vectors differ. When no task overrides x the
    // whole batch shares one upload, which is the Q/K/V and gate/up case: paying count
    // copies of the same vector there is pure waste.
    std::uint64_t x_offsets[kMaxBatch];
    std::uint64_t x_span = 0;
    const std::size_t x_bytes = cols * sizeof(float);
    bool per_task_x = false;
    for (std::size_t i = 0; i < count; ++i) {
        per_task_x = per_task_x || tasks[i].x != nullptr;
    }
    if (per_task_x) {
        for (std::size_t i = 0; i < count; ++i) {
            x_offsets[i] = x_span;
            x_span = (x_span + x_bytes + 255u) & ~static_cast<std::uint64_t>(255u);
        }
    } else {
        x_span = (x_bytes + 255u) & ~static_cast<std::uint64_t>(255u);
        for (std::size_t i = 0; i < count; ++i) {
            x_offsets[i] = 0;
        }
    }
    if (!reserve_scratch(s, x_span, span)) {
        return false;
    }
    if (per_task_x) {
        for (std::size_t i = 0; i < count; ++i) {
            std::memcpy(static_cast<std::uint8_t*>(s.x_cpu) + x_offsets[i],
                        tasks[i].x ? tasks[i].x : x, x_bytes);
        }
    } else {
        std::memcpy(static_cast<std::uint8_t*>(s.x_cpu), x, x_bytes);
    }

    auto* params_base = static_cast<std::uint8_t*>(s.params_cpu);
    for (std::size_t i = 0; i < count; ++i) {
        auto* params = reinterpret_cast<GemvParams*>(params_base + 512 + 256 * i);
        params->rows = static_cast<std::uint32_t>(tasks[i].rows);
        params->blocks_per_row = static_cast<std::uint32_t>(cols / kElemsPerBlock);
        params->rows_per_group = kRowsPerGroup;
        params->reserved = 0;
    }

    s.allocator->Reset();
    s.list->Reset(s.allocator.Get(), s.pso_gemv.Get());
    s.list->SetComputeRootSignature(s.root.Get());
    if (s.trace) {
        s.list->EndQuery(s.ts_heap.Get(), D3D12_QUERY_TYPE_TIMESTAMP, 0);
    }
    const bool use_rt_b = gemm_rt_enabled() && s.pso_gemm_rt != nullptr;
    for (std::size_t i = 0; i < count; ++i) {
        s.list->SetComputeRootConstantBufferView(
            0, s.params->GetGPUVirtualAddress() + 512 + 256 * i);
        s.list->SetComputeRootShaderResourceView(1, quants[i]->GetGPUVirtualAddress());
        s.list->SetComputeRootShaderResourceView(2, scales[i]);
        s.list->SetComputeRootShaderResourceView(3,
                                                 s.xbuf->GetGPUVirtualAddress() + x_offsets[i]);
        s.list->SetComputeRootUnorderedAccessView(5, s.ybuf->GetGPUVirtualAddress() + offsets[i]);
        s.list->Dispatch(static_cast<UINT>((tasks[i].rows + kRowsPerGroup - 1) / kRowsPerGroup), 1,
                         1);
    }
    if (s.trace) {
        s.list->EndQuery(s.ts_heap.Get(), D3D12_QUERY_TYPE_TIMESTAMP, 1);
    }

    D3D12_RESOURCE_BARRIER barrier{};
    barrier.Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
    barrier.Transition.pResource = s.ybuf.Get();
    barrier.Transition.Subresource = D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES;
    barrier.Transition.StateBefore = D3D12_RESOURCE_STATE_UNORDERED_ACCESS;
    barrier.Transition.StateAfter = D3D12_RESOURCE_STATE_COPY_SOURCE;
    s.list->ResourceBarrier(1, &barrier);
    s.list->CopyBufferRegion(s.yread.Get(), 0, s.ybuf.Get(), 0, span);
    barrier.Transition.StateBefore = D3D12_RESOURCE_STATE_COPY_SOURCE;
    barrier.Transition.StateAfter = D3D12_RESOURCE_STATE_UNORDERED_ACCESS;
    s.list->ResourceBarrier(1, &barrier);
    if (s.trace) {
        s.list->EndQuery(s.ts_heap.Get(), D3D12_QUERY_TYPE_TIMESTAMP, 2);
        s.list->ResolveQueryData(s.ts_heap.Get(), D3D12_QUERY_TYPE_TIMESTAMP, 0, 3,
                                 s.ts_read.Get(), 0);
    }
    s.list->Close();

    const std::uint64_t qkv_mark = s.stats.wait_us;
    if (!execute_and_wait(s)) {
        return false;
    }
    s.stats.qkv_wait_us += s.stats.wait_us - qkv_mark;
    accumulate_gpu_us(s, s.stats.qkv_gpu_us, 0, 1);
    accumulate_gpu_us(s, s.stats.qkv_copy_us, 1, 2);
    {
        std::uint64_t dev = 0;
        accumulate_gpu_us(s, dev, 0, 1);
        note_dev(s, Comp::Projections, dev);
    }

    void* mapped = nullptr;
    const D3D12_RANGE read_range{0, span};
    if (FAILED(s.yread->Map(0, &read_range, &mapped))) {
        return false;
    }
    const auto* base = static_cast<const std::uint8_t*>(mapped);
    for (std::size_t i = 0; i < count; ++i) {
        std::memcpy(tasks[i].y, base + offsets[i], tasks[i].rows * sizeof(float));
    }
    const D3D12_RANGE write_range{0, 0};
    s.yread->Unmap(0, &write_range);
    s.stats.dispatches += count;
    ++s.stats.batches;
    return true;
}

bool gemv_locked(State& s, const std::uint8_t* weights, const float* x, float* y,
                 std::size_t rows, std::size_t columns) {
    using clock = std::chrono::steady_clock;
    auto us_since = [](clock::time_point start) {
        return static_cast<std::uint64_t>(
            std::chrono::duration_cast<std::chrono::microseconds>(clock::now() - start).count());
    };

    if (columns % kElemsPerBlock != 0) {
        return false;
    }
    WeightEntry* entry = lookup_weights(s, weights, rows, columns);
    if (!entry) {
        return false;
    }

    auto mark = clock::now();
    const std::size_t blocks_per_row = columns / kElemsPerBlock;
    if (!reserve_scratch(s, columns * sizeof(float), rows * sizeof(float))) {
        return false;
    }
    std::memcpy(s.x_cpu, x, columns * sizeof(float));

    auto* params = static_cast<GemvParams*>(s.params_cpu);
    params->rows = static_cast<std::uint32_t>(rows);
    params->blocks_per_row = static_cast<std::uint32_t>(blocks_per_row);
    params->rows_per_group = kRowsPerGroup;
    params->reserved = 0;
    s.stats.prep_us += us_since(mark);

    mark = clock::now();
    s.allocator->Reset();
    s.list->Reset(s.allocator.Get(), s.pso_gemv.Get());
    s.stats.reset_us += us_since(mark);

    mark = clock::now();
    s.list->SetComputeRootSignature(s.root.Get());
    s.list->SetComputeRootConstantBufferView(0, s.params->GetGPUVirtualAddress());
    s.list->SetComputeRootShaderResourceView(1, entry->quants->GetGPUVirtualAddress());
    s.list->SetComputeRootShaderResourceView(2, entry->scales_va);
    s.list->SetComputeRootShaderResourceView(3, s.xbuf->GetGPUVirtualAddress());
    s.list->SetComputeRootUnorderedAccessView(5, s.ybuf->GetGPUVirtualAddress());

    mark = clock::now();
    if (s.trace) {
        s.list->EndQuery(s.ts_heap.Get(), D3D12_QUERY_TYPE_TIMESTAMP, 0);
    }
    s.list->Dispatch(static_cast<UINT>((rows + kRowsPerGroup - 1) / kRowsPerGroup), 1, 1);
    if (s.trace) {
        s.list->EndQuery(s.ts_heap.Get(), D3D12_QUERY_TYPE_TIMESTAMP, 1);
    }

    if (!s.no_readback) {
        D3D12_RESOURCE_BARRIER barrier{};
        barrier.Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
        barrier.Transition.pResource = s.ybuf.Get();
        barrier.Transition.Subresource = D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES;
        barrier.Transition.StateBefore = D3D12_RESOURCE_STATE_UNORDERED_ACCESS;
        barrier.Transition.StateAfter = D3D12_RESOURCE_STATE_COPY_SOURCE;
        s.list->ResourceBarrier(1, &barrier);
        s.list->CopyBufferRegion(s.yread.Get(), 0, s.ybuf.Get(), 0, rows * sizeof(float));
        barrier.Transition.StateBefore = D3D12_RESOURCE_STATE_COPY_SOURCE;
        barrier.Transition.StateAfter = D3D12_RESOURCE_STATE_UNORDERED_ACCESS;
        s.list->ResourceBarrier(1, &barrier);
    }
    if (s.trace) {
        s.list->ResolveQueryData(s.ts_heap.Get(), D3D12_QUERY_TYPE_TIMESTAMP, 0, 2,
                                 s.ts_read.Get(), 0);
    }
    s.list->Close();
    s.stats.record_us += us_since(mark);

    mark = clock::now();
    ID3D12CommandList* lists[] = {s.list.Get()};
    s.queue->ExecuteCommandLists(1, lists);
    if (!wait_gpu(s)) {
        return false;
    }
    s.stats.wait_us += us_since(mark);

    mark = clock::now();
    if (!s.no_readback) {
        void* mapped = nullptr;
        const D3D12_RANGE read_range{0, rows * sizeof(float)};
        if (FAILED(s.yread->Map(0, &read_range, &mapped))) {
            return false;
        }
        std::memcpy(y, mapped, rows * sizeof(float));
        const D3D12_RANGE write_range{0, 0};
        s.yread->Unmap(0, &write_range);
    }

    if (s.trace) {
        std::uint64_t* stamps = nullptr;
        const D3D12_RANGE stamp_range{0, 2 * sizeof(std::uint64_t)};
        if (SUCCEEDED(s.ts_read->Map(0, &stamp_range, reinterpret_cast<void**>(&stamps)))) {
            if (stamps[1] > stamps[0]) {
                s.stats.gpu_us += static_cast<std::uint64_t>(
                    static_cast<double>(stamps[1] - stamps[0]) * 1000000.0 /
                    static_cast<double>(s.ts_freq));
            }
            const D3D12_RANGE none{0, 0};
            s.ts_read->Unmap(0, &none);
        }
    }
    s.stats.readback_us += us_since(mark);
    ++s.stats.dispatches;
    return true;
}

// `reps` records the dispatch that many times inside the one timestamp bracket; see
// gemm_q8_0_timed for why a single dispatch cannot be timed this way. Every production
// caller keeps the default of one.
bool gemm_locked(State& s, const std::uint8_t* weights, const float* input, float* output,
                 std::size_t tokens, std::size_t rows, std::size_t columns,
                 std::size_t reps = 1, GemmTiming* timing = nullptr) {
    if (columns % kElemsPerBlock != 0) {
        return false;
    }
    if (reps == 0) {
        reps = 1;
    }
    if (timing) {
        *timing = {};
    }
    WeightEntry* entry = lookup_weights(s, weights, rows, columns);
    if (!entry) {
        return false;
    }

    const std::size_t blocks_per_row = columns / kElemsPerBlock;
    // ZEN_D3D12_DP4A=1 selects the int8-activation kernel: roughly 4x fewer inner
    // loop instructions, but it changes the arithmetic, so the fp32 path stays the
    // default and the parity tests cover it at full precision.
    static const bool use_dp4a = [] {
        const char* e = std::getenv("ZEN_D3D12_DP4A");
        return e && e[0] == '1';
    }();
    const bool dp4a = use_dp4a && s.pso_gemm_dp4a != nullptr;
    // GEMM v3 (verify tile, opt-in, bit-identical): 1024-thread groups, 8
    // tokens per tile. It takes precedence over v2 when both gates are on
    // (verify T wants the 8-tile); DP4A still outranks both.
    const bool use_v3 = !dp4a && gemm_v3_enabled() && s.pso_gemm_v3 != nullptr;
    const bool use_v2 = !dp4a && !use_v3 && gemm_v2_enabled() && s.pso_gemm_v2 != nullptr;
    const bool use_fused = !dp4a && !use_v3 && !use_v2 && gemm_fused_enabled() && s.pso_gemm_fused != nullptr;
    const bool use_sh = !dp4a && !use_v3 && !use_v2 && !use_fused && !gemm_t_enabled() &&
                        gemm_sh_enabled() && s.pso_gemm_sh != nullptr;
    // Register-tiled kernel: a 2D grid over (row tiles, token tiles) instead of the 1D
    // row grid whose token loop re-read the weights once per 64-token group. Preferred
    // whenever it is available and DP4A is off, unless ZEN_D3D12_GEMM_T=0.
    // Integer-domain kernel: raw weights, dp4a, block-level scales. Outranks the fp32
    // tiles whenever the CSO exists (Shader Model 6.4+).
    const bool use_i8 = !dp4a && gemm_i8_enabled() && s.pso_gemm_i8 != nullptr;
    // Split-K: the i8 tile re-reads its activation slab once per row tile, and at
    // K = 8192 that slab is 4 MB per token tile, so it no longer stays resident and the
    // activation stream runs at VRAM latency (removing those loads alone took ffn_down
    // from 3.3 ms to 0.47 ms at T=512). Splitting K gives each workgroup a quarter of
    // the row, i.e. a 1 MB slab, and sums the partials afterwards. Opt-in:
    // ZEN_D3D12_GEMM_I8_SPLITK=<2..8>. Only this single-GEMM path is split (the batched
    // and prefill-plan dispatches are not), so while the flag is on gemm_batch parity
    // cross-checks see the ~4e-5 difference between the two summation orders. Four
    // splits measured slower than two (0.89 vs 0.49 ms). The threshold is 512 and not
    // lower because T=256 is already the fast side of the collapse - ffn_down there is
    // 0.272/0.282 ms unsplit against 0.310/0.317 split, and only T=512 goes from
    // 2.27/2.64 ms (spread 27-34%) to 0.485/0.509 (spread 2-4%).
    static const std::uint32_t i8_splitk = [] {
        const char* e = std::getenv("ZEN_D3D12_GEMM_I8_SPLITK");
        const long v = e ? std::strtol(e, nullptr, 10) : 0L;
        return (v >= 2 && v <= 8) ? static_cast<std::uint32_t>(v) : 0u;
    }();
    const bool use_split = use_i8 && i8_splitk > 1u && tokens >= 512 &&
                           s.pso_gemm_i8_split && s.pso_gemm_i8_reduce;
    // Prequantised activations: a separate pass derives the per-(token, 32-column) int8
    // blocks and their scales once per call, and the i8 kernel then reads 1 byte per
    // element instead of the fp32 slab it would re-load and re-quantise in every row
    // tile (16.8 MB -> 4.2 MB at T=512 for ffn-down). The prep pass mirrors the kernel's
    // arithmetic exactly, so the bits do not change. Opt-in: ZEN_D3D12_GEMM_I8_PREQUANT=1.
    const bool use_pq = use_i8 && !use_split && gemm_i8_prequant_enabled() &&
                        s.pso_gemm_i8_pq && s.pso_gemm_i8_prep;
    const bool use_t = !dp4a && !use_i8 && gemm_t_enabled() && s.pso_gemm_t != nullptr;
    const std::uint32_t tile_v2 = use_v3 ? kTokensPerTileV3
                                    : (use_v2 ? kTokensPerTileV2 : kTokensPerTile);
    const std::uint32_t rpg_v2 = use_v3 ? kGemmRowsPerGroupV3
                                   : (use_v2 ? kGemmRowsPerGroupV2 : kGemmRowsPerGroup);

    const std::size_t xscale_bytes = tokens * sizeof(float);
    const std::size_t x_bytes = dp4a ? tokens * columns
        : (use_fused ? tokens * columns * sizeof(float)
        : (((tokens + tile_v2 - 1) / tile_v2 * tile_v2) * columns * sizeof(float)));
    const std::size_t y_bytes = tokens * rows * sizeof(float);
    if (!reserve_scratch(s, x_bytes, y_bytes + (dp4a ? xscale_bytes : 0))) {
        return false;
    }
    if (use_split) {
        const std::size_t part_bytes = tokens * rows * i8_splitk * sizeof(float);
        if (!s.gemm_partials || part_bytes > s.gemm_partials_cap) {
            s.gemm_partials.Reset();
            s.gemm_partials = create_buffer(s.device.Get(), part_bytes,
                                            D3D12_HEAP_TYPE_DEFAULT,
                                            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                                            D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS);
            if (!s.gemm_partials) {
                s.gemm_partials_cap = 0;
                return false;
            }
            s.gemm_partials_cap = part_bytes;
        }
    }
    if (dp4a) {
        // One scale per token: max|x|/127, finer than the per-32-element scale the
        // weights already carry. The scale table is kept in its own vector: the
        // staging region handed back by reserve_scratch is exactly x_bytes, so
        // writing past it (as an earlier version did) overflows the heap.
        auto* qdst = static_cast<std::int8_t*>(s.x_cpu);
        std::vector<float> scales(tokens);
        for (std::size_t t = 0; t < tokens; ++t) {
            const float* src = input + t * columns;
            float amax = 0.0f;
            for (std::size_t c = 0; c < columns; ++c) {
                const float a = src[c] < 0.0f ? -src[c] : src[c];
                amax = a > amax ? a : amax;
            }
            const float inv = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
            scales[t] = (amax > 0.0f) ? (amax / 127.0f) : 0.0f;
            std::int8_t* dst = qdst + t * columns;
            for (std::size_t c = 0; c < columns; ++c) {
                float v = src[c] * inv;
                v = v > 127.0f ? 127.0f : (v < -127.0f ? -127.0f : v);
                dst[c] = static_cast<std::int8_t>(std::lround(v));
            }
        }
        if (!s.gemm_xscale || xscale_bytes > s.gemm_xscale_cap) {
            s.gemm_xscale.Reset();
            s.gemm_xscale = create_buffer(s.device.Get(), xscale_bytes, D3D12_HEAP_TYPE_UPLOAD,
                                          D3D12_RESOURCE_STATE_GENERIC_READ);
            if (!s.gemm_xscale) {
                s.gemm_xscale_cap = 0;
                return false;
            }
            if (FAILED(s.gemm_xscale->Map(0, nullptr, &s.gemm_xscale_cpu))) {
                s.gemm_xscale_cap = 0;
                return false;
            }
            s.gemm_xscale_cap = xscale_bytes;
        }
        std::memcpy(s.gemm_xscale_cpu, scales.data(), xscale_bytes);
    } else {
        const std::size_t padded_tokens = x_bytes / (columns * sizeof(float));
        std::memcpy(s.x_cpu, input, tokens * columns * sizeof(float));
        if (padded_tokens > tokens) {
            std::memset(static_cast<std::uint8_t*>(s.x_cpu) + tokens * columns * sizeof(float), 0,
                        (padded_tokens - tokens) * columns * sizeof(float));
        }
    }

    std::size_t xprep_act_bytes = 0;
    if (use_pq) {
        // int8 activations followed by the per-(token, block) scales in one allocation, so
        // the kernel reaches both through the u1 root UAV at two offsets.
        xprep_act_bytes = tokens * columns;
        const std::size_t total = xprep_act_bytes + tokens * blocks_per_row * sizeof(float);
        if (!s.gemm_xprep || total > s.gemm_xprep_cap) {
            s.gemm_xprep.Reset();
            s.gemm_xprep = create_buffer(s.device.Get(), total, D3D12_HEAP_TYPE_DEFAULT,
                                         D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                                         D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS);
            if (!s.gemm_xprep) {
                s.gemm_xprep_cap = 0;
                return false;
            }
            s.gemm_xprep_cap = total;
        }
        auto* prep = reinterpret_cast<I8PrepParams*>(
            static_cast<std::uint8_t*>(s.params_cpu) + 512);
        prep->blocks = static_cast<std::uint32_t>(blocks_per_row);
        prep->columns = static_cast<std::uint32_t>(columns);
        prep->tokens = static_cast<std::uint32_t>(tokens);
    }

    auto* params = reinterpret_cast<GemmParams*>(static_cast<std::uint8_t*>(s.params_cpu) + 256);
    params->rows = static_cast<std::uint32_t>(rows);
    params->blocks_per_row = static_cast<std::uint32_t>(blocks_per_row);
    params->token_count = static_cast<std::uint32_t>(tokens);
    // The i8 kernel does not read tokens_per_tile; the split build takes its split
    // count from there and the reduction reads it back.
    params->tokens_per_tile = use_split ? i8_splitk : tile_v2;

    s.allocator->Reset();
    s.list->Reset(s.allocator.Get(),
                  use_i8 ? s.pso_gemm_i8.Get()
                  : use_t ? s.pso_gemm_t.Get()
                  : dp4a ? s.pso_gemm_dp4a.Get()
                        : (use_fused ? s.pso_gemm_fused.Get()
                        : (use_v3 ? s.pso_gemm_v3.Get()
                        : (use_v2 ? s.pso_gemm_v2.Get()
                        : (use_sh ? s.pso_gemm_sh.Get() : s.pso_gemm.Get())))));
    s.list->SetComputeRootSignature(s.root.Get());
    s.list->SetComputeRootConstantBufferView(0, s.params->GetGPUVirtualAddress() + 256);
    s.list->SetComputeRootShaderResourceView(1, entry->quants->GetGPUVirtualAddress());
    s.list->SetComputeRootShaderResourceView(2, entry->scales_va);
    s.list->SetComputeRootShaderResourceView(3, s.xbuf->GetGPUVirtualAddress());
    s.list->SetComputeRootShaderResourceView(
        4, dp4a ? s.gemm_xscale->GetGPUVirtualAddress() : s.xbuf->GetGPUVirtualAddress());
    s.list->SetComputeRootUnorderedAccessView(5, s.ybuf->GetGPUVirtualAddress());

    if (s.trace) {
        s.list->EndQuery(s.ts_heap.Get(), D3D12_QUERY_TYPE_TIMESTAMP, 0);
    }
    if (use_pq) {
        // One prep dispatch per call, inside the timestamp bracket: the number this call
        // reports is the whole prequantised path (prep + the rep GEMMs), not the kernel
        // alone. Activations are read at t2, blocks written at u0, scales at u1.
        s.list->SetPipelineState(s.pso_gemm_i8_prep.Get());
        s.list->SetComputeRootConstantBufferView(0, s.params->GetGPUVirtualAddress() + 512);
        s.list->SetComputeRootUnorderedAccessView(5, s.gemm_xprep->GetGPUVirtualAddress());
        s.list->SetComputeRootUnorderedAccessView(6, s.gemm_xprep->GetGPUVirtualAddress() +
                                                  xprep_act_bytes);
        const std::uint32_t prep_threads =
            static_cast<std::uint32_t>(tokens * blocks_per_row);
        s.list->Dispatch((prep_threads + 255u) / 256u, 1, 1);
        uav_barrier(s, s.gemm_xprep.Get());
        s.list->SetPipelineState(s.pso_gemm_i8_pq.Get());
        s.list->SetComputeRootConstantBufferView(0, s.params->GetGPUVirtualAddress() + 256);
        s.list->SetComputeRootUnorderedAccessView(6, s.gemm_xprep->GetGPUVirtualAddress());
        s.list->SetComputeRootUnorderedAccessView(5, s.ybuf->GetGPUVirtualAddress());
    }
    // The DP4A kernel uses the same 32-row tiling as the fp32 path; only the inner
    // loop differs. Keeping them equal avoids a second dispatch geometry.
    // (v2 uses its own 8-row tiling; dp4a forces v1 tiling.)
    const std::uint32_t rows_per_group = dp4a ? kGemmRowsPerGroup : rpg_v2;
    for (std::size_t rep = 0; rep < reps; ++rep) {
    if (use_split) {
        // One dispatch per K split, then a UAV barrier and the sum of the partials.
        s.list->SetPipelineState(s.pso_gemm_i8_split.Get());
        s.list->SetComputeRootUnorderedAccessView(5, s.gemm_partials->GetGPUVirtualAddress());
        s.list->Dispatch(static_cast<UINT>((rows + kGemmRowsPerGroupI8 - 1) / kGemmRowsPerGroupI8),
                         static_cast<UINT>((tokens + kGemmTokensPerTileI8 - 1) /
                                           kGemmTokensPerTileI8),
                         i8_splitk);
        uav_barrier(s, s.gemm_partials.Get());
        s.list->SetPipelineState(s.pso_gemm_i8_reduce.Get());
        s.list->SetComputeRootUnorderedAccessView(5, s.ybuf->GetGPUVirtualAddress());
        s.list->SetComputeRootUnorderedAccessView(6, s.gemm_partials->GetGPUVirtualAddress());
        const std::uint32_t elements = static_cast<std::uint32_t>(tokens * rows);
        s.list->Dispatch(static_cast<UINT>((elements + 255u) / 256u), 1, 1);
        // The next rep overwrites the partials this reduction just read.
        uav_barrier(s, s.gemm_partials.Get());
    } else if (use_i8) {
        // Integer kernel tile: 128 rows x 128 tokens, 8x4 accumulators per thread.
        s.list->Dispatch(static_cast<UINT>((rows + kGemmRowsPerGroupI8 - 1) / kGemmRowsPerGroupI8),
                         static_cast<UINT>((tokens + kGemmTokensPerTileI8 - 1) /
                                           kGemmTokensPerTileI8),
                         1);
    } else if (use_t) {
        // One workgroup per (64-row, 64-token) output tile. The kernel reads only
        // in-range tokens/rows, so the staging buffer needs no tile padding.
        s.list->Dispatch(static_cast<UINT>((rows + kGemmRowsPerGroupT - 1) / kGemmRowsPerGroupT),
                         static_cast<UINT>((tokens + kGemmTokensPerTileT - 1) / kGemmTokensPerTileT),
                         1);
    } else if (use_fused) {
        s.list->Dispatch(static_cast<UINT>((rows + 3u) / 4u), static_cast<UINT>((tokens + 3u) / 4u), 1);
    } else {
        s.list->Dispatch(static_cast<std::uint32_t>((rows + rows_per_group - 1) / rows_per_group), 1, 1);
    }
    }
    if (s.trace) {
        s.list->EndQuery(s.ts_heap.Get(), D3D12_QUERY_TYPE_TIMESTAMP, 1);
    }

    if (!s.no_readback) {
        D3D12_RESOURCE_BARRIER barrier{};
        barrier.Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
        barrier.Transition.pResource = s.ybuf.Get();
        barrier.Transition.Subresource = D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES;
        barrier.Transition.StateBefore = D3D12_RESOURCE_STATE_UNORDERED_ACCESS;
        barrier.Transition.StateAfter = D3D12_RESOURCE_STATE_COPY_SOURCE;
        s.list->ResourceBarrier(1, &barrier);
        s.list->CopyBufferRegion(s.yread.Get(), 0, s.ybuf.Get(), 0, y_bytes);
        barrier.Transition.StateBefore = D3D12_RESOURCE_STATE_COPY_SOURCE;
        barrier.Transition.StateAfter = D3D12_RESOURCE_STATE_UNORDERED_ACCESS;
        s.list->ResourceBarrier(1, &barrier);
    }
    // Stamp 2 closes the copy region: 0..1 is the dispatch, 1..2 the readback copy.
    // Without it prefill had no GPU timing at all, and NO_READBACK was silently
    // ignored here, so an earlier "readback ruled out" test proved nothing.
    if (s.trace) {
        s.list->EndQuery(s.ts_heap.Get(), D3D12_QUERY_TYPE_TIMESTAMP, 2);
        s.list->ResolveQueryData(s.ts_heap.Get(), D3D12_QUERY_TYPE_TIMESTAMP, 0, 3,
                                 s.ts_read.Get(), 0);
    }
    s.list->Close();

    const auto start = std::chrono::steady_clock::now();
    ID3D12CommandList* lists[] = {s.list.Get()};
    ++s.stats.submits;
    s.queue->ExecuteCommandLists(1, lists);
    if (!wait_gpu(s)) {
        return false;
    }
    s.stats.wait_us += static_cast<std::uint64_t>(
        std::chrono::duration_cast<std::chrono::microseconds>(std::chrono::steady_clock::now() - start)
            .count());

    if (!s.no_readback) {
        void* mapped = nullptr;
        const D3D12_RANGE read_range{0, y_bytes};
        if (FAILED(s.yread->Map(0, &read_range, &mapped))) {
            return false;
        }
        std::memcpy(output, mapped, y_bytes);
        const D3D12_RANGE write_range{0, y_bytes};
        s.yread->Unmap(0, &write_range);
    }

    if (s.trace) {
        std::uint64_t* stamps = nullptr;
        const D3D12_RANGE stamp_range{0, 3 * sizeof(std::uint64_t)};
        if (SUCCEEDED(s.ts_read->Map(0, &stamp_range, reinterpret_cast<void**>(&stamps)))) {
            const double to_us = 1000000.0 / static_cast<double>(s.ts_freq);
            if (stamps[1] > stamps[0]) {
                const double span_us = static_cast<double>(stamps[1] - stamps[0]) * to_us;
                s.stats.gpu_us += static_cast<std::uint64_t>(span_us);
                if (timing) {
                    timing->dispatch_us = span_us / static_cast<double>(reps);
                    timing->samples = 1;
                }
            }
            if (stamps[2] > stamps[1]) {
                // One copy follows the whole repetition group, so it is per submission
                // and is deliberately not divided by reps.
                const double copy_us = static_cast<double>(stamps[2] - stamps[1]) * to_us;
                s.stats.gpu_copy_us += static_cast<std::uint64_t>(copy_us);
                if (timing) {
                    timing->copy_us = copy_us;
                }
            }
            const D3D12_RANGE none{0, 0};
            s.ts_read->Unmap(0, &none);
        }
    }
    s.stats.dispatches += reps;
    return true;
}

// Batched prefill GEMM: N tasks share one input payload, one command list, one
// fence wait, one packed readback. Measured on RDNA4 (warm): a lone submit costs
// ~1.1 ms round trip after ~0.4 ms of actual kernel, so collapsing 3 Q|K|V or
// 2 gate|up submissions into one each cuts ~0.7-0.8 ms of queue latency per
// removed submit. Results are bit-identical to the unbatched gemm_locked path:
// same PSO, same parameter layout, only the execution wrapper differs.
bool gemm_batch_locked(State& s, const float* x, const GemmTask* tasks,
                       std::size_t count, std::size_t tokens,
                       std::size_t columns) {
    if (count == 0 || count > kMaxBatch) {
        return false;
    }
    if (columns % kElemsPerBlock != 0) {
        return false;
    }
    for (std::size_t i = 0; i < count; ++i) {
        if (!tasks[i].weights || !tasks[i].y || !tasks[i].rows) {
            return false;
        }
    }

    // Refcount the weight buffers before recording: a lookup_weights() call in
    // this loop may trip the VRAM budget and clear residency, which would free
    // an entry already captured but not yet bound (F-09, same as gemv_batch).
    ComPtr<ID3D12Resource> quants[kMaxBatch];
    std::uint64_t scales[kMaxBatch];
    for (std::size_t i = 0; i < count; ++i) {
        WeightEntry* entry = lookup_weights(s, tasks[i].weights, tasks[i].rows, columns);
        if (!entry) {
            return false;
        }
        quants[i] = entry->quants;
        scales[i] = entry->scales_va;
    }

    const std::size_t blocks_per_row = columns / kElemsPerBlock;
    // The register-tiled kernel must be selected here as well as in gemm_locked: the
    // parity test requires the batch wrapper to be bit-identical to separate single
    // submissions, which only holds while both paths dispatch the same kernel.
    // Same kernel selection as gemm_locked, including the integer kernel: prefill
    // goes through this batch wrapper, so leaving it on the fp32 tile would mean the
    // i8 kernel only ever ran in the parity tool.
    const bool use_i8_b = gemm_i8_enabled() && s.pso_gemm_i8 != nullptr;
    // Prequantised activations: one prep pass serves every task in this batch, since they
    // all read the same activation matrix. See gemm_i8_prequant_enabled.
    const bool use_pq_b = use_i8_b && gemm_i8_prequant_enabled() &&
                          s.pso_gemm_i8_pq && s.pso_gemm_i8_prep;
    const bool use_t_b = !use_i8_b && gemm_t_enabled() && s.pso_gemm_t != nullptr;
    const bool use_v3_b = !use_t_b && gemm_v3_enabled() && s.pso_gemm_v3 != nullptr;
    const bool use_v2_b = !use_t_b && !use_v3_b && gemm_v2_enabled() && s.pso_gemm_v2 != nullptr;
    const bool use_fused_b = !use_t_b && !use_v3_b && !use_v2_b && gemm_fused_enabled() && s.pso_gemm_fused != nullptr;
    const bool use_sh_b = !use_t_b && !use_v3_b && !use_v2_b && !use_fused_b && gemm_sh_enabled() && s.pso_gemm_sh != nullptr;
    const bool use_rt_b = !use_t_b && !use_v3_b && !use_v2_b && !use_fused_b && !use_sh_b && gemm_rt_enabled() && s.pso_gemm_rt != nullptr;
    const std::uint32_t tile_b = use_i8_b ? kGemmTokensPerTileI8
                              : use_t_b ? kGemmTokensPerTileT
                              : use_v3_b ? kTokensPerTileV3
                              : (use_v2_b ? kTokensPerTileV2 : kTokensPerTile);
    const std::uint32_t rpg_b = use_v3_b ? kGemmRowsPerGroupV3
                            : (use_v2_b ? kGemmRowsPerGroupV2 : kGemmRowsPerGroup);
    const std::size_t padded_tokens =
        (tokens + tile_b - 1) / tile_b * tile_b;
    const std::size_t x_bytes = padded_tokens * columns * sizeof(float);
    // Outputs packed back-to-back in the shared UAV buffer at 256-byte offsets,
    // mirroring gemv_batch_locked - EXCEPT the region size: the gemm shader
    // writes y[t*rows + r] for every token, so each task's region is
    // tokens*rows floats (the gemv vector case would be rows floats only).
    // Getting this wrong made later dispatches overwrite earlier outputs.
    std::uint64_t offsets[kMaxBatch];
    std::uint64_t span = 0;
    for (std::size_t i = 0; i < count; ++i) {
        offsets[i] = span;
        const std::uint64_t y_bytes =
            static_cast<std::uint64_t>(tokens) * tasks[i].rows * sizeof(float);
        span = (span + y_bytes + 255u) & ~static_cast<std::uint64_t>(255u);
    }
    if (!reserve_scratch(s, x_bytes, span)) {
        return false;
    }
    std::memcpy(s.x_cpu, x, tokens * columns * sizeof(float));
    if (padded_tokens > tokens) {
        std::memset(static_cast<std::uint8_t*>(s.x_cpu) + tokens * columns * sizeof(float), 0,
                    (padded_tokens - tokens) * columns * sizeof(float));
    }
    for (std::size_t i = 0; i < count; ++i) {
        auto* params = reinterpret_cast<GemmParams*>(
            static_cast<std::uint8_t*>(s.params_cpu) + 1024 + 256 * i);
        params->rows = static_cast<std::uint32_t>(tasks[i].rows);
        params->blocks_per_row = static_cast<std::uint32_t>(blocks_per_row);
        params->token_count = static_cast<std::uint32_t>(tokens);
        params->tokens_per_tile = tile_b;
    }

    std::size_t xprep_act_bytes = 0;
    if (use_pq_b) {
        // Shared by every task in the batch: same allocation layout as gemm_locked.
        xprep_act_bytes = tokens * columns;
        const std::size_t total = xprep_act_bytes + tokens * blocks_per_row * sizeof(float);
        if (!s.gemm_xprep || total > s.gemm_xprep_cap) {
            s.gemm_xprep.Reset();
            s.gemm_xprep = create_buffer(s.device.Get(), total, D3D12_HEAP_TYPE_DEFAULT,
                                         D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                                         D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS);
            if (!s.gemm_xprep) {
                s.gemm_xprep_cap = 0;
                return false;
            }
            s.gemm_xprep_cap = total;
        }
        auto* prep = reinterpret_cast<I8PrepParams*>(
            static_cast<std::uint8_t*>(s.params_cpu) + 512);
        prep->blocks = static_cast<std::uint32_t>(blocks_per_row);
        prep->columns = static_cast<std::uint32_t>(columns);
        prep->tokens = static_cast<std::uint32_t>(tokens);
    }

    s.allocator->Reset();
    s.list->Reset(s.allocator.Get(),
                  use_i8_b ? s.pso_gemm_i8.Get()
                  : use_t_b ? s.pso_gemm_t.Get()
                  : (use_fused_b ? s.pso_gemm_fused.Get()
                  : (use_v3_b ? s.pso_gemm_v3.Get()
                  : (use_v2_b ? s.pso_gemm_v2.Get() : s.pso_gemm.Get()))));
    s.list->SetComputeRootSignature(s.root.Get());
    if (s.trace) {
        s.list->EndQuery(s.ts_heap.Get(), D3D12_QUERY_TYPE_TIMESTAMP, 0);
    }
    if (use_pq_b) {
        // One prep pass for the whole batch, inside the timestamp bracket so the reported
        // time is the prequantised path (prep + every task), not the kernels alone.
        s.list->SetPipelineState(s.pso_gemm_i8_prep.Get());
        s.list->SetComputeRootConstantBufferView(0, s.params->GetGPUVirtualAddress() + 512);
        s.list->SetComputeRootShaderResourceView(3, s.xbuf->GetGPUVirtualAddress());
        s.list->SetComputeRootUnorderedAccessView(5, s.gemm_xprep->GetGPUVirtualAddress());
        s.list->SetComputeRootUnorderedAccessView(6, s.gemm_xprep->GetGPUVirtualAddress() +
                                                  xprep_act_bytes);
        const std::uint32_t prep_threads =
            static_cast<std::uint32_t>(tokens * blocks_per_row);
        s.list->Dispatch((prep_threads + 255u) / 256u, 1, 1);
        uav_barrier(s, s.gemm_xprep.Get());
        s.list->SetPipelineState(s.pso_gemm_i8_pq.Get());
        s.list->SetComputeRootUnorderedAccessView(6, s.gemm_xprep->GetGPUVirtualAddress());
    }
    // Each dispatch writes a disjoint y region, so no UAV barrier is needed
    // between them (same reasoning as gemv_batch_locked).
    for (std::size_t i = 0; i < count; ++i) {
        s.list->SetComputeRootConstantBufferView(
            0, s.params->GetGPUVirtualAddress() + 1024 + 256 * i);
        s.list->SetComputeRootShaderResourceView(1, quants[i]->GetGPUVirtualAddress());
        s.list->SetComputeRootShaderResourceView(2, scales[i]);
        s.list->SetComputeRootShaderResourceView(3, s.xbuf->GetGPUVirtualAddress());
        s.list->SetComputeRootUnorderedAccessView(5, s.ybuf->GetGPUVirtualAddress() + offsets[i]);
        if (s.trace) {
            // A page fault names only an address, so the bindings recorded for this list
            // are what attribute it to a tensor.
            std::printf("[d3d12] gemmB i=%zu rows=%zu cols=%zu tok=%zu w=0x%llx s=0x%llx "
                        "x=0x%llx y=0x%llx\n",
                        i, tasks[i].rows, columns, tokens,
                        static_cast<unsigned long long>(quants[i]->GetGPUVirtualAddress()),
                        static_cast<unsigned long long>(scales[i]),
                        static_cast<unsigned long long>(s.xbuf->GetGPUVirtualAddress()),
                        static_cast<unsigned long long>(s.ybuf->GetGPUVirtualAddress() + offsets[i]));
            std::fflush(stdout);
        }
        if (use_i8_b) {
            // 128 rows x 128 tokens per workgroup: the tile covers two 64-token
            // subtiles so each staged B block is consumed by both.
            s.list->Dispatch(
                static_cast<UINT>((tasks[i].rows + kGemmRowsPerGroupI8 - 1) / kGemmRowsPerGroupI8),
                static_cast<UINT>((tokens + kGemmTokensPerTileI8 - 1) / kGemmTokensPerTileI8),
                1);
        } else if (use_t_b) {
            s.list->Dispatch(static_cast<UINT>((tasks[i].rows + kGemmRowsPerGroupT - 1) / kGemmRowsPerGroupT),
                             static_cast<UINT>((tokens + kGemmTokensPerTileT - 1) / kGemmTokensPerTileT), 1);
        } else if (use_fused_b) {
            s.list->Dispatch(
                static_cast<UINT>((tasks[i].rows + 3u) / 4u),
                static_cast<UINT>((tokens + 3u) / 4u), 1);
        } else {
            s.list->Dispatch(
                static_cast<UINT>((tasks[i].rows + rpg_b - 1) / rpg_b), 1, 1);
        }
    }
    if (s.trace) {
        s.list->EndQuery(s.ts_heap.Get(), D3D12_QUERY_TYPE_TIMESTAMP, 1);
    }

    if (!s.no_readback) {
        D3D12_RESOURCE_BARRIER barrier{};
        barrier.Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
        barrier.Transition.pResource = s.ybuf.Get();
        barrier.Transition.Subresource = D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES;
        barrier.Transition.StateBefore = D3D12_RESOURCE_STATE_UNORDERED_ACCESS;
        barrier.Transition.StateAfter = D3D12_RESOURCE_STATE_COPY_SOURCE;
        s.list->ResourceBarrier(1, &barrier);
        s.list->CopyBufferRegion(s.yread.Get(), 0, s.ybuf.Get(), 0, span);
        barrier.Transition.StateBefore = D3D12_RESOURCE_STATE_COPY_SOURCE;
        barrier.Transition.StateAfter = D3D12_RESOURCE_STATE_UNORDERED_ACCESS;
        s.list->ResourceBarrier(1, &barrier);
    }
    if (s.trace) {
        s.list->EndQuery(s.ts_heap.Get(), D3D12_QUERY_TYPE_TIMESTAMP, 2);
        s.list->ResolveQueryData(s.ts_heap.Get(), D3D12_QUERY_TYPE_TIMESTAMP, 0, 3,
                                 s.ts_read.Get(), 0);
    }
    s.list->Close();

    if (!execute_and_wait(s)) {
        return false;
    }

    if (!s.no_readback) {
        void* mapped = nullptr;
        const D3D12_RANGE read_range{0, span};
        if (FAILED(s.yread->Map(0, &read_range, &mapped))) {
            return false;
        }
        const auto* base = static_cast<const std::uint8_t*>(mapped);
        for (std::size_t i = 0; i < count; ++i) {
            std::memcpy(tasks[i].y, base + offsets[i],
                        tokens * tasks[i].rows * sizeof(float));
        }
        const D3D12_RANGE write_range{0, 0};
        s.yread->Unmap(0, &write_range);
    }
    s.stats.dispatches += count;
    ++s.stats.batches;
    return true;
}

// Register-tiled RT variant (fp32 only). Mirrors gemm_locked but uses 64x64 tile.
bool gemm_rt_locked(State& s, const std::uint8_t* weights, const float* input, float* output,
                    std::size_t tokens, std::size_t rows, std::size_t columns) {
    if (columns % kElemsPerBlock != 0) {
        return false;
    }
    WeightEntry* entry = lookup_weights(s, weights, rows, columns);
    if (!entry) {
        return false;
    }
    const std::size_t blocks_per_row = columns / kElemsPerBlock;
    const std::size_t x_bytes = tokens * columns * sizeof(float);
    const std::size_t y_bytes = tokens * rows * sizeof(float);
    if (!reserve_scratch(s, x_bytes, y_bytes)) {
        return false;
    }
    std::memcpy(s.x_cpu, input, tokens * columns * sizeof(float));

    auto* params = reinterpret_cast<GemmParams*>(static_cast<std::uint8_t*>(s.params_cpu) + 256);
    params->rows = static_cast<std::uint32_t>(rows);
    params->blocks_per_row = static_cast<std::uint32_t>(blocks_per_row);
    params->token_count = static_cast<std::uint32_t>(tokens);
    params->tokens_per_tile = 64;

    s.allocator->Reset();
    s.list->Reset(s.allocator.Get(), s.pso_gemm_rt.Get());
    s.list->SetComputeRootSignature(s.root.Get());
    s.list->SetComputeRootConstantBufferView(0, s.params->GetGPUVirtualAddress() + 256);
    s.list->SetComputeRootShaderResourceView(1, entry->quants->GetGPUVirtualAddress());
    s.list->SetComputeRootShaderResourceView(2, entry->scales_va);
    s.list->SetComputeRootShaderResourceView(3, s.xbuf->GetGPUVirtualAddress());
    s.list->SetComputeRootShaderResourceView(4, s.xbuf->GetGPUVirtualAddress());
    s.list->SetComputeRootUnorderedAccessView(5, s.ybuf->GetGPUVirtualAddress());

    if (s.trace) {
        s.list->EndQuery(s.ts_heap.Get(), D3D12_QUERY_TYPE_TIMESTAMP, 0);
    }
    const std::uint32_t gx = static_cast<std::uint32_t>((rows + 3u) / 4u);
    const std::uint32_t gy = static_cast<std::uint32_t>((tokens + 7u) / 8u);
    s.list->Dispatch(gx, gy, 1);
    if (s.trace) {
        s.list->EndQuery(s.ts_heap.Get(), D3D12_QUERY_TYPE_TIMESTAMP, 1);
    }

    if (!s.no_readback) {
        D3D12_RESOURCE_BARRIER barrier{};
        barrier.Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
        barrier.Transition.pResource = s.ybuf.Get();
        barrier.Transition.Subresource = D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES;
        barrier.Transition.StateBefore = D3D12_RESOURCE_STATE_UNORDERED_ACCESS;
        barrier.Transition.StateAfter = D3D12_RESOURCE_STATE_COPY_SOURCE;
        s.list->ResourceBarrier(1, &barrier);
        s.list->CopyBufferRegion(s.yread.Get(), 0, s.ybuf.Get(), 0, y_bytes);
        barrier.Transition.StateBefore = D3D12_RESOURCE_STATE_COPY_SOURCE;
        barrier.Transition.StateAfter = D3D12_RESOURCE_STATE_UNORDERED_ACCESS;
        s.list->ResourceBarrier(1, &barrier);
    }
    if (s.trace) {
        s.list->EndQuery(s.ts_heap.Get(), D3D12_QUERY_TYPE_TIMESTAMP, 2);
        s.list->ResolveQueryData(s.ts_heap.Get(), D3D12_QUERY_TYPE_TIMESTAMP, 0, 3,
                                 s.ts_read.Get(), 0);
    }
    s.list->Close();

    const auto start = std::chrono::steady_clock::now();
    ID3D12CommandList* lists[] = {s.list.Get()};
    ++s.stats.submits;
    s.queue->ExecuteCommandLists(1, lists);
    if (!wait_gpu(s)) {
        return false;
    }
    s.stats.wait_us += static_cast<std::uint64_t>(
        std::chrono::duration_cast<std::chrono::microseconds>(std::chrono::steady_clock::now() - start)
            .count());

    if (!s.no_readback) {
        void* mapped = nullptr;
        const D3D12_RANGE read_range{0, y_bytes};
        if (FAILED(s.yread->Map(0, &read_range, &mapped))) {
            return false;
        }
        std::memcpy(output, mapped, y_bytes);
        const D3D12_RANGE write_range{0, 0};
        s.yread->Unmap(0, &write_range);
    }
    ++s.stats.dispatches;
    return true;
}

bool gemm_rt_batch(State& s, const float* x, const GemmTask* tasks,
                   std::size_t count, std::size_t tokens, std::size_t columns) {
    if (count == 0 || count > kMaxBatch) {
        return false;
    }
    if (columns % kElemsPerBlock != 0) {
        return false;
    }
    for (std::size_t i = 0; i < count; ++i) {
        if (!tasks[i].weights || !tasks[i].y || !tasks[i].rows) {
            return false;
        }
    }
    ComPtr<ID3D12Resource> quants[kMaxBatch];
    std::uint64_t scales[kMaxBatch];
    for (std::size_t i = 0; i < count; ++i) {
        WeightEntry* entry = lookup_weights(s, tasks[i].weights, tasks[i].rows, columns);
        if (!entry) {
            return false;
        }
        quants[i] = entry->quants;
        scales[i] = entry->scales_va;
    }
    const std::size_t blocks_per_row = columns / kElemsPerBlock;
    const std::size_t x_bytes = tokens * columns * sizeof(float);
    std::uint64_t offsets[kMaxBatch];
    std::uint64_t span = 0;
    for (std::size_t i = 0; i < count; ++i) {
        offsets[i] = span;
        const std::uint64_t y_bytes =
            static_cast<std::uint64_t>(tokens) * tasks[i].rows * sizeof(float);
        span = (span + y_bytes + 255u) & ~static_cast<std::uint64_t>(255u);
    }
    if (!reserve_scratch(s, x_bytes, span)) {
        return false;
    }
    std::memcpy(s.x_cpu, x, tokens * columns * sizeof(float));

    for (std::size_t i = 0; i < count; ++i) {
        auto* params = reinterpret_cast<GemmParams*>(
            static_cast<std::uint8_t*>(s.params_cpu) + 1024 + 256 * i);
        params->rows = static_cast<std::uint32_t>(tasks[i].rows);
        params->blocks_per_row = static_cast<std::uint32_t>(blocks_per_row);
        params->token_count = static_cast<std::uint32_t>(tokens);
        params->tokens_per_tile = 64;
    }

    s.allocator->Reset();
    s.list->Reset(s.allocator.Get(), s.pso_gemm_rt.Get());
    s.list->SetComputeRootSignature(s.root.Get());
    if (s.trace) {
        s.list->EndQuery(s.ts_heap.Get(), D3D12_QUERY_TYPE_TIMESTAMP, 0);
    }
    for (std::size_t i = 0; i < count; ++i) {
        s.list->SetComputeRootConstantBufferView(
            0, s.params->GetGPUVirtualAddress() + 1024 + 256 * i);
        s.list->SetComputeRootShaderResourceView(1, quants[i]->GetGPUVirtualAddress());
        s.list->SetComputeRootShaderResourceView(2, scales[i]);
        s.list->SetComputeRootShaderResourceView(3, s.xbuf->GetGPUVirtualAddress());
        s.list->SetComputeRootShaderResourceView(4, s.xbuf->GetGPUVirtualAddress());
        s.list->SetComputeRootUnorderedAccessView(5, s.ybuf->GetGPUVirtualAddress() + offsets[i]);
        std::uint32_t gx = static_cast<std::uint32_t>((tasks[i].rows + 3u) / 4u);
        std::uint32_t gy = static_cast<std::uint32_t>((tokens + 7u) / 8u);
        s.list->Dispatch(gx, gy, 1);
    }
    if (s.trace) {
        s.list->EndQuery(s.ts_heap.Get(), D3D12_QUERY_TYPE_TIMESTAMP, 1);
    }

    if (!s.no_readback) {
        D3D12_RESOURCE_BARRIER barrier{};
        barrier.Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
        barrier.Transition.pResource = s.ybuf.Get();
        barrier.Transition.Subresource = D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES;
        barrier.Transition.StateBefore = D3D12_RESOURCE_STATE_UNORDERED_ACCESS;
        barrier.Transition.StateAfter = D3D12_RESOURCE_STATE_COPY_SOURCE;
        s.list->ResourceBarrier(1, &barrier);
        s.list->CopyBufferRegion(s.yread.Get(), 0, s.ybuf.Get(), 0, span);
        barrier.Transition.StateBefore = D3D12_RESOURCE_STATE_COPY_SOURCE;
        barrier.Transition.StateAfter = D3D12_RESOURCE_STATE_UNORDERED_ACCESS;
        s.list->ResourceBarrier(1, &barrier);
    }
    if (s.trace) {
        s.list->EndQuery(s.ts_heap.Get(), D3D12_QUERY_TYPE_TIMESTAMP, 2);
        s.list->ResolveQueryData(s.ts_heap.Get(), D3D12_QUERY_TYPE_TIMESTAMP, 0, 3,
                                 s.ts_read.Get(), 0);
    }
    s.list->Close();

    if (!execute_and_wait(s)) {
        return false;
    }

    if (!s.no_readback) {
        void* mapped = nullptr;
        const D3D12_RANGE read_range{0, span};
        if (FAILED(s.yread->Map(0, &read_range, &mapped))) {
            return false;
        }
        const auto* base = static_cast<const std::uint8_t*>(mapped);
        for (std::size_t i = 0; i < count; ++i) {
            std::memcpy(tasks[i].y, base + offsets[i],
                        tokens * tasks[i].rows * sizeof(float));
        }
        const D3D12_RANGE write_range{0, 0};
        s.yread->Unmap(0, &write_range);
    }
    s.stats.dispatches += count;
    ++s.stats.batches;
    return true;
}

// Public entry for batched prefill GEMM.
bool gemm_q8_0_batch(const float* x, const GemmTask* tasks, std::size_t count,
                     std::size_t tokens, std::size_t columns) noexcept {
    if (count == 0 || count > kMaxBatch) {
        return false;
    }
    if (columns % kElemsPerBlock != 0) {
        return false;
    }
    // Mirror the single-gemm entry gates so the batch path cannot bypass a
    // size, experimental, or DP4A decision the single path honours. The batch
    // kernel is the fp32 variant only: with DP4A on, the single path would run
    // int8-activation math and the batch would silently differ.
    if (!gemm_opted_in()) {
        return false;
    }
    if (dp4a_enabled()) {
        return false;
    }
    if (tokens == 0) {
        return false;
    }
    for (std::size_t i = 0; i < count; ++i) {
        if (!tasks[i].weights || !tasks[i].y || !tasks[i].rows) {
            return false;
        }
        if (tokens * tasks[i].rows * columns < kMinElements) {
            return false;
        }
    }
    State& s = state();
    std::lock_guard<std::mutex> lock(s.mutex);
    if (!init_locked(s)) {
        return false;
    }
    if (gemm_rt_enabled() && s.pso_gemm_rt != nullptr) {
        if (gemm_rt_batch(s, x, tasks, count, tokens, columns)) {
            return true;
        }
    }
    return gemm_batch_locked(s, x, tasks, count, tokens, columns);
}

// FlashAttention for prefill with KV cache: computes multi-head attention for all tokens in parallel
// on GPU. Input Q is [tokens, heads, head_dim], K/V come from device KV cache.
// Output is [tokens, heads, head_dim].
// Uses tiled FlashAttention algorithm with causal masking and KV cache.
// Returns false if not supported (falls back to CPU attention).
// FlashAttention scratch: Q upload staging (read as an SRV), the device output, and
// the readback buffer. Created in the state each buffer rests in between calls, so the
// round trip is identical on first and later use. Shared by the standalone entry and
// by the fused prefill front, which also needs the output buffer.
bool ensure_flash_scratch(State& s, std::size_t q_bytes, std::size_t out_bytes) {
    static const bool fa_stage = [] {
        const char* e = std::getenv("ZEN_D3D12_FA_STAGE");
        return e && e[0] == '1';
    }();
    if (s.fa_q && s.fa_out && s.fa_rd && s.fa_cap >= q_bytes &&
        (!fa_stage || (s.fa_qup && s.fa_qdev))) {
        return true;
    }
    s.fa_q.Reset();
    s.fa_out.Reset();
    s.fa_rd.Reset();
    s.fa_qup.Reset();
    s.fa_qdev.Reset();
    s.fa_q_cpu = nullptr;
    s.fa_qup_cpu = nullptr;
    s.fa_cap = 0;
    const std::size_t cap = q_bytes > out_bytes ? q_bytes : out_bytes;
    s.fa_q = create_buffer(s.device.Get(), cap, D3D12_HEAP_TYPE_UPLOAD,
                           D3D12_RESOURCE_STATE_GENERIC_READ);
    s.fa_out = create_buffer(s.device.Get(), cap, D3D12_HEAP_TYPE_DEFAULT,
                             D3D12_RESOURCE_STATE_COPY_SOURCE,
                             D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS);
    s.fa_rd = create_buffer(s.device.Get(), cap, D3D12_HEAP_TYPE_READBACK,
                            D3D12_RESOURCE_STATE_COPY_DEST);
    if (fa_stage) {
        s.fa_qdev = create_buffer(s.device.Get(), cap, D3D12_HEAP_TYPE_DEFAULT,
                                  D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
        s.fa_qup = create_buffer(s.device.Get(), cap, D3D12_HEAP_TYPE_UPLOAD,
                                 D3D12_RESOURCE_STATE_GENERIC_READ);
    }
    if (!(s.fa_q && s.fa_out && s.fa_rd && (!fa_stage || (s.fa_qup && s.fa_qdev)))) {
        return false;
    }
    if (FAILED(s.fa_q->Map(0, nullptr, &s.fa_q_cpu))) {
        return false;
    }
    if (fa_stage && FAILED(s.fa_qup->Map(0, nullptr, &s.fa_qup_cpu))) {
        return false;
    }
    s.fa_cap = cap;
    return true;
}

// Which prefill attention kernel to record.
//
//   Keys32  - shaders/flash_attention_keys.hlsl: one lane owns one key, so a tile of
//             32 keys costs one max and one sum instead of 32 reductions. The cross-lane
//             tree stays inside 32-lane blocks, so it does not care whether the device
//             runs 32- or 64-lane waves. Requires head_dim exactly 128 (32 float4 lanes
//             per row) and one workgroup per GQA group, i.e. heads / kv_heads == 4.
//   Keys64  - shaders/flash_attention_keys64.hlsl: the same one-lane-per-key design
//             widened to head_dim 64, where a 32-lane block carries two query heads and
//             a 16-key tile. Same requirement heads / kv_heads == 4.
//   Tokens8 - shaders/flash_attention_tile.hlsl: kFlashTokensPerWorkgroup query
//             tokens per wave with the dimensions across the lanes. The general
//             tiled fallback; the count comes from shaders/flash_attention_common.h.
//   Legacy  - shaders/flash_attention.hlsl: one wave per (token, head).
enum class FlashKernel { Legacy, Tokens8, Keys32, Keys64 };

inline const char* flash_kernel_name(FlashKernel k) {
    switch (k) {
    case FlashKernel::Keys32: return "keys";
    case FlashKernel::Keys64: return "keys64";
    case FlashKernel::Tokens8: return "tile";
    default: return "legacy";
    }
}

// ZEN_D3D12_FLASH_T=0 drops both tiled kernels; ZEN_D3D12_FLASH_KEYS=0 drops only the
// keys-across-lanes one, which is what makes a same-window A/B possible.
inline FlashKernel flash_kernel_pick(const State& s, std::size_t heads,
                                     std::size_t kv_heads, std::size_t head_dim) {
    static const bool tiled_on = [] {
        const char* e = std::getenv("ZEN_D3D12_FLASH_T");
        return !(e && e[0] == '0');
    }();
    static const bool keys_on = [] {
        const char* e = std::getenv("ZEN_D3D12_FLASH_KEYS");
        return !(e && e[0] == '0');
    }();
    if (!tiled_on || !s.wave_tile_ok || !s.pso_flash_tile || head_dim > 128 ||
        kv_heads > heads || (heads % kv_heads) != 0) {
        return FlashKernel::Legacy;
    }
    if (keys_on && s.pso_flash_keys && head_dim == 128 && (heads / kv_heads) == 4) {
        return FlashKernel::Keys32;
    }
    if (keys_on && s.pso_flash_keys64 && head_dim == 64 && (heads / kv_heads) == 4) {
        return FlashKernel::Keys64;
    }
    return FlashKernel::Tokens8;
}

// Records the FlashAttention dispatch into the command list that is already open. The
// caller owns the resource states: Q readable as an SRV, both KV caches readable as
// SRVs, and `out_va` writable as a UAV. The standalone entry does the Q upload and the
// readback around this; the fused prefill front runs it in the same list as the QKV
// GEMM, qk norm, rope and KV append, so a prefill layer pays ONE fence for the whole
// attention half and the data is already where the kernel wants it.
// `param_slot` moves the cbuffer when several layers share one command list: the block
// carries kv_cache_base, which is the layer's slice of the KV cache, so two queued layers
// writing slot 0 make the earlier one attend over the later one's slice. Untouched by
// every other dispatch in a layer, which is why it is a parameter and not a constant.
void flash_record_locked(State& s, std::uint64_t q_va, std::uint64_t out_va,
                         std::size_t tokens, std::size_t heads, std::size_t kv_heads,
                         std::size_t head_dim, float inv_scale, std::size_t layer,
                         std::size_t start_pos, std::uint64_t param_slot = 0) {
    struct FlashAttnParamsCB {
        uint32_t tokens;
        uint32_t heads;
        uint32_t kv_heads;
        uint32_t head_dim;
        float inv_scale;
        uint32_t kv_cache_base;
        uint32_t kv_cache_stride;
        uint32_t valid_kv_tokens;
        uint32_t start_pos;
        uint32_t first_pos;
        uint32_t pad0;
        uint32_t pad1;
    };
    FlashAttnParamsCB cb{};
    cb.tokens = static_cast<uint32_t>(tokens);
    cb.heads = static_cast<uint32_t>(heads);
    cb.kv_heads = static_cast<uint32_t>(kv_heads);
    cb.head_dim = static_cast<uint32_t>(head_dim);
    cb.inv_scale = inv_scale;
    cb.kv_cache_base =
        static_cast<uint32_t>(layer * s.kv_context * s.kv_heads * s.kv_head_dim);
    cb.kv_cache_stride = static_cast<uint32_t>(s.kv_heads * s.kv_head_dim);
    cb.valid_kv_tokens = static_cast<uint32_t>(start_pos + tokens);
    cb.start_pos = static_cast<uint32_t>(start_pos);
    cb.first_pos = 0;
    cb.pad0 = 0;
    cb.pad1 = 0;
    // Slot 0 is the flash CB when one layer owns the list; every other slot belongs to the
    // GEMMs, qk-norm and rope dispatches around it. A carried list passes a slot per layer.
    std::memcpy(static_cast<std::uint8_t*>(s.params_cpu) + param_slot, &cb, sizeof(cb));

    // Prefill attention kernel: keys-across-lanes, the tiled kernel's block of query
    // tokens (kFlashTokensPerWorkgroup), or legacy.
    const FlashKernel fk = flash_kernel_pick(s, heads, kv_heads, head_dim);
    if (s.trace) {
        std::printf("[d3d12] flash_attention: kernel=%s layer=%zu tokens=%zu\n",
                    flash_kernel_name(fk), layer, tokens);
    }
    s.list->SetComputeRootSignature(s.root.Get());
    ID3D12PipelineState* flash_pso = s.pso_flash_attn.Get();
    if (fk == FlashKernel::Tokens8) {
        flash_pso = s.pso_flash_tile.Get();
    } else if (fk == FlashKernel::Keys32) {
        flash_pso = s.pso_flash_keys.Get();
    } else if (fk == FlashKernel::Keys64) {
        flash_pso = s.pso_flash_keys64.Get();
    }
    s.list->SetPipelineState(flash_pso);
    s.list->SetComputeRootConstantBufferView(0,
                                             s.params->GetGPUVirtualAddress() + param_slot);
    s.list->SetComputeRootShaderResourceView(1, q_va);
    s.list->SetComputeRootShaderResourceView(2, s.kcache->GetGPUVirtualAddress());
    s.list->SetComputeRootShaderResourceView(3, s.vcache->GetGPUVirtualAddress());
    s.list->SetComputeRootUnorderedAccessView(5, out_va);
    if (fk == FlashKernel::Keys32 || fk == FlashKernel::Keys64) {
        // One workgroup per GQA group (4 query heads sharing a KV head) per token.
        s.list->Dispatch(static_cast<uint32_t>(heads / 4), static_cast<uint32_t>(tokens), 1);
    } else {
        // The tiled kernel covers kFlashTokensPerWorkgroup query tokens per
        // workgroup (the same constant its shader compiled in), the legacy one
        // covers a single token per workgroup either way.
        const uint32_t q_blocks = (fk == FlashKernel::Tokens8)
                                      ? static_cast<uint32_t>((tokens + kFlashTokensPerWorkgroup - 1) / kFlashTokensPerWorkgroup)
                                      : static_cast<uint32_t>(tokens);
        s.list->Dispatch(static_cast<uint32_t>(heads), q_blocks, 1);
    }
}

bool flash_attention_prefill(const float* q, const float* k, const float* v, float* out,
                             std::size_t tokens, std::size_t heads, std::size_t kv_heads,
                             std::size_t head_dim, float inv_scale,
                             std::size_t layer, std::size_t start_pos,
                             std::size_t kv_context, std::size_t k_cache_heads,
                             std::size_t k_cache_head_dim, bool q_on_device) noexcept {
    (void)k; (void)v; // K/V from host not used; read from device KV cache

    State& s = state();
    std::lock_guard<std::mutex> lock(s.mutex);
    if (!init_locked(s)) {
        if (s.trace) std::printf("[d3d12] flash_attention: FAIL - init_locked\n");
        return false;
    }
    if ((!q && !q_on_device) || tokens == 0 || heads == 0 || kv_heads == 0 || head_dim == 0) {
        if (s.trace) std::printf("[d3d12] flash_attention: FAIL - null ptr or zero dims\n");
        return false;
    }
    // Only support head_dim up to 128 (shared memory limit)
    if (head_dim > 128) {
        if (s.trace) std::printf("[d3d12] flash_attention: FAIL - head_dim > 128\n");
        return false;
    }
    // Only support up to 16 kv_heads (shared memory limit)
    if (kv_heads > 16) {
        if (s.trace) std::printf("[d3d12] flash_attention: FAIL - kv_heads > 16\n");
        return false;
    }
    // Only support up to 64 heads
    if (heads > 64) {
        if (s.trace) std::printf("[d3d12] flash_attention: FAIL - heads > 64\n");
        return false;
    }
    // Only support tokens that are reasonable for BLOCK_Q=32
    if (tokens > 2048) {
        if (s.trace) std::printf("[d3d12] flash_attention: FAIL - tokens > 2048\n");
        return false;
    }
    if (!s.pso_flash_attn) {
        if (s.trace) std::printf("[d3d12] flash_attention: FAIL - pso_flash_attn null\n");
        return false;
    }
    if (!s.kcache || !s.vcache) {
        if (s.trace) std::printf("[d3d12] flash_attention: FAIL - kcache/vcache null\n");
        return false; // KV cache not configured
    }
    // The layer stride must come from the context the cache was actually
    // allocated with, never from the caller. A caller that passes the model's
    // maximum context here (131072) while the cache was configured for 160
    // produces a stride 256 MB too large per layer, and the shader page-faults
    // on layer 1 - which is exactly how this backend used to lose the device.
    if (kv_heads != s.kv_heads || head_dim != s.kv_head_dim) {
        if (s.trace) std::printf("[d3d12] flash_attention: FAIL - kv shape %zu/%zu != cache %zu/%zu\n",
                                 kv_heads, head_dim, s.kv_heads, s.kv_head_dim);
        return false;
    }
    if (layer >= s.kv_layers) {
        if (s.trace) std::printf("[d3d12] flash_attention: FAIL - layer %zu >= kv_layers %zu\n",
                                 layer, s.kv_layers);
        return false;
    }
    if (start_pos + tokens > s.kv_context) {
        if (s.trace) std::printf("[d3d12] flash_attention: FAIL - start_pos %zu + tokens %zu > kv_context %zu\n",
                                 start_pos, tokens, s.kv_context);
        return false;
    }
    const std::size_t kv_ctx = s.kv_context;
    if (q_on_device) {
        const std::size_t need = tokens * heads * head_dim * sizeof(float);
        if (!s.front_dev || s.front_bytes < need) {
            if (s.trace) {
                std::printf("[d3d12] flash_attention: FAIL - no device Q (%zu < %zu)\n",
                            s.front_bytes, need);
            }
            return false;
        }
    }

    if (s.trace) std::printf("[d3d12] flash_attention: START tokens=%zu heads=%zu kv_heads=%zu head_dim=%zu layer=%zu start_pos=%zu\n",
                         tokens, heads, kv_heads, head_dim, layer, start_pos);

    // Upload Q to device (K/V are already in KV cache)
    const std::size_t q_bytes = tokens * heads * head_dim * sizeof(float);
    const std::size_t out_bytes = tokens * heads * head_dim * sizeof(float);

    // Grow the reusable scratch only when the batch got bigger. Every device
    // buffer is created in the state it holds between calls, so the round trip
    // below is identical on the first and every later use.
    //
    // Q is the one buffer that is NOT in a default heap. Q arrives in host RAM
    // (the QKV GEMM reads it back), so it has to cross the bus either way; with
    // a DEFAULT-heap SRV it crossed twice - once into upload staging and once
    // again in a CopyBufferRegion into VRAM - and that second copy measured
    // 0.44 ms per layer at 512 tokens. An UPLOAD heap buffer is legally readable
    // as an SRV, so the host memcpy is now the only transfer and the resource
    // needs no state transitions at all.
    // Ablation gate: ZEN_D3D12_FA_STAGE=1 restores the old two-hop Q upload
    // (host -> staging, then a CopyBufferRegion into a DEFAULT-heap SRV) so the
    // two paths can be compared under the same load, in one session.
    static const bool fa_stage = [] {
        const char* e = std::getenv("ZEN_D3D12_FA_STAGE");
        return e && e[0] == '1';
    }();
    if (!ensure_flash_scratch(s, q_bytes, out_bytes)) {
        if (s.trace) std::printf("[d3d12] flash_attention: FAIL - scratch\n");
        return false;
    }
    // Device Q: the fused attention front leaves the rotated q in front_dev, so the
    // kernel reads it there and this call performs no host transfer at all.
    ID3D12Resource* qbuf = q_on_device ? s.front_dev.Get()
                                       : (fa_stage ? s.fa_qdev.Get() : s.fa_q.Get());
    ID3D12Resource* outbuf = s.fa_out.Get();

    // Direct path: the memcpy target IS the SRV buffer, so it is the only
    // transfer. Parallel there because the target is host-visible GPU memory
    // (write-combined): 0.59 ms over four threads against 1.15 ms on one. Staged
    // path: the memcpy fills system-memory staging, where one thread is enough.
    const auto upload_start = std::chrono::steady_clock::now();
    if (q_on_device) {
        // No transfer: Q is already in VRAM.
    } else if (fa_stage) {
        std::memcpy(s.fa_qup_cpu, q, q_bytes);
    } else {
        copy_parallel(s.fa_q_cpu, q, q_bytes);
    }
    const auto gpu_copy_start = std::chrono::steady_clock::now();

    if (fa_stage) {
        s.allocator->Reset();
        s.list->Reset(s.allocator.Get(), nullptr);
        transition(s, qbuf, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
                   D3D12_RESOURCE_STATE_COPY_DEST);
        s.list->CopyBufferRegion(qbuf, 0, s.fa_qup.Get(), 0, q_bytes);
        transition(s, qbuf, D3D12_RESOURCE_STATE_COPY_DEST,
                   D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
        s.list->Close();
        ID3D12CommandList* lists[] = {s.list.Get()};
        s.queue->ExecuteCommandLists(1, lists);
        s.fence_value += 1;
        if (FAILED(s.queue->Signal(s.fence.Get(), s.fence_value)) ||
            FAILED(s.fence->SetEventOnCompletion(s.fence_value, s.fence_event))) {
            if (s.trace) std::printf("[d3d12] flash_attention: FAIL - staging fence\n");
            return false;
        }
        WaitForSingleObject(s.fence_event, INFINITE);
    }

    s.allocator->Reset();
    s.list->Reset(s.allocator.Get(), nullptr);
    // The KV caches live in UNORDERED_ACCESS (decode writes them from compute and its
    // attention reads them as UAVs). This shader reads them as SRVs, so they take one
    // NSR cycle here - once per prefill submission, never per decode token.
    transition(s, s.kcache.Get(), D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
               D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
    transition(s, s.vcache.Get(), D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
               D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);

    // Set up constant buffer for FlashAttentionWithCache
    struct FlashAttnParamsCB {
        uint32_t tokens;
        uint32_t heads;
        uint32_t kv_heads;
        uint32_t head_dim;
        float inv_scale;
        uint32_t kv_cache_base;
        uint32_t kv_cache_stride;
        uint32_t valid_kv_tokens;
        uint32_t start_pos;
        uint32_t first_pos;
        uint32_t pad0;
        uint32_t pad1;
    };
    FlashAttnParamsCB cb{};
    cb.tokens = static_cast<uint32_t>(tokens);
    cb.heads = static_cast<uint32_t>(heads);
    cb.kv_heads = static_cast<uint32_t>(kv_heads);
    cb.head_dim = static_cast<uint32_t>(head_dim);
    cb.inv_scale = inv_scale;
    cb.kv_cache_base = static_cast<uint32_t>(layer * kv_ctx * kv_heads * head_dim);
    cb.kv_cache_stride = static_cast<uint32_t>(kv_heads * head_dim);
    cb.valid_kv_tokens = static_cast<uint32_t>(start_pos + tokens);
    cb.start_pos = static_cast<uint32_t>(start_pos);
    cb.first_pos = 0;
    cb.pad0 = 0;
    cb.pad1 = 0;
    
    // Use params buffer for constant data
    std::memcpy(s.params_cpu, &cb, sizeof(cb));
    
    // Kernel choice, root signature and PSO are bound by flash_record_locked below (it
    // repeats the pick because the fused front calls it directly); binding them here as
    // well only installed a pipeline that the next call replaced before any dispatch.
    if (q_on_device) {
        transition(s, s.front_dev.Get(), D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                   D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
    }
    // Transition output to copy source, after first bringing it out of the state
    // it was left in by the previous call.
    transition(s, outbuf, D3D12_RESOURCE_STATE_COPY_SOURCE,
               D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
    flash_record_locked(s, qbuf->GetGPUVirtualAddress(), outbuf->GetGPUVirtualAddress(),
                        tokens, heads, kv_heads, head_dim, inv_scale, layer, start_pos);
    // Hand the caches back to the decode path in the UAV state it assumes.
    transition(s, s.kcache.Get(), D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
               D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
    transition(s, s.vcache.Get(), D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
               D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
    if (q_on_device) {
        // Back to the state the next front submission creates it in.
        transition(s, s.front_dev.Get(), D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
                   D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
    }
    // A null `out` means the caller keeps the result on the device: the FFN chain
    // reads it from fa_out, so it stays in UNORDERED_ACCESS and the readback of the
    // whole attention output (~8 MB per layer at T=512) does not happen.
    const bool keep_out = out == nullptr;
    if (!keep_out) {
        transition(s, outbuf, D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                   D3D12_RESOURCE_STATE_COPY_SOURCE);
        s.list->CopyBufferRegion(s.fa_rd.Get(), 0, outbuf, 0, out_bytes);
    }
    s.list->Close();

    const auto dispatch_start = std::chrono::steady_clock::now();
    if (!execute_and_wait(s)) {
        const double ms = std::chrono::duration<double, std::milli>(
                              std::chrono::steady_clock::now() - dispatch_start)
                              .count();
        std::fprintf(stderr,
                     "[d3d12] flash_attention: FAIL - execute_and_wait after %.2f ms "
                     "(layer=%zu tokens=%zu)\n",
                     ms, layer, tokens);
        report_device_removed(s.device.Get(), "flash_attention_prefill");
        return false;
    }
    const auto readback_start = std::chrono::steady_clock::now();
    if (!keep_out) {
        void* mapped = nullptr;
        const D3D12_RANGE read_range{0, out_bytes};
        if (FAILED(s.fa_rd->Map(0, &read_range, &mapped))) {
            if (s.trace) std::printf("[d3d12] flash_attention: FAIL - readback Map\n");
            return false;
        }
        copy_parallel(out, mapped, out_bytes);
        const D3D12_RANGE write_range{0, 0};
        s.fa_rd->Unmap(0, &write_range);
    }

    if (s.trace) {
        const auto now = std::chrono::steady_clock::now();
        const double gpu_ms = std::chrono::duration<double, std::milli>(
                                  readback_start - dispatch_start).count();
        const double read_ms =
            std::chrono::duration<double, std::milli>(now - readback_start).count();
        const double up_ms = std::chrono::duration<double, std::milli>(
                                 gpu_copy_start - upload_start).count();
        const double rec_ms = std::chrono::duration<double, std::milli>(
                                  dispatch_start - gpu_copy_start).count();
        std::printf("[d3d12] flash_attention: gpu %.2f ms layer=%zu (upload %.2f, record %.2f, "
                    "dispatch+fence %.2f, readback %.2f)\n",
                    up_ms + rec_ms + gpu_ms + read_ms, layer, up_ms, rec_ms, gpu_ms, read_ms);
    }
    return true;
}

// Public API functions in zen::d3d12 namespace
bool enabled() noexcept {
    const char* trace_env = std::getenv("ZEN_D3D12_TRACE");
    bool trace = trace_env && trace_env[0] == '1';
    bool opt = opted_in();
    if (!opt) {
        if (trace) std::printf("[d3d12] enabled: FAIL - opted_in=%d\n", opt);
        return false;
    }
    State& s = state();
    std::lock_guard<std::mutex> lock(s.mutex);
    if (trace) std::printf("[d3d12] enabled: ready=%d opted_in=%d\n", s.ready, opt);
    // Return true if backend is available (opted in), even if not yet initialized.
    // Callers that need initialization should call init() explicitly.
    return true;
}

const AdapterInfo* info() noexcept {
    State& s = state();
    std::lock_guard<std::mutex> lock(s.mutex);
    if (!s.ready) {
        return nullptr;
    }
    return &s.adapter;
}

const Stats& stats() noexcept { return state().stats; }

#if defined(ZEN_HAS_DSTORAGE)
bool measure_dstorage_host_file(const wchar_t* path, std::uint64_t file_bytes) noexcept {
    if (!path || !file_bytes) return false;
    State& s = state();
    std::lock_guard<std::mutex> lock(s.mutex);
    if (!init_locked(s)) {
        ++s.stats.dstorage_compare_failures;
        return false;
    }
    std::uint64_t bytes = 0, mmap_us = 0, dstorage_us = 0;
    if (!dstorage_compare_host_reads(path, file_bytes, &bytes, &mmap_us, &dstorage_us) ||
        bytes != file_bytes * 3 || !mmap_us || !dstorage_us) {
        ++s.stats.dstorage_compare_failures;
        return false;
    }
    s.stats.dstorage_compare_bytes += bytes;
    s.stats.mmap_read_us += mmap_us;
    s.stats.dstorage_host_read_us += dstorage_us;
    return true;
}

bool measure_dstorage_upload(const wchar_t* path, std::uint64_t file_bytes) noexcept {
    if (!path || !file_bytes) return false;
    State& s = state();
    std::lock_guard<std::mutex> lock(s.mutex);
    if (!init_locked(s) || !s.adapter.gpu_upload_heap_supported) {
        ++s.stats.dstorage_upload_failures;
        return false;
    }
    std::uint64_t bytes = 0, first_us = 0, second_us = 0;
    if (!dstorage_read_upload_heap(s.device.Get(), path, file_bytes, &bytes, &first_us,
                                   &second_us) ||
        bytes != file_bytes || !first_us || !second_us) {
        ++s.stats.dstorage_upload_failures;
        return false;
    }
    s.stats.dstorage_upload_bytes += bytes;
    s.stats.dstorage_upload_us += first_us;
    s.stats.dstorage_upload_warm_us += second_us;
    return true;
}

#else
bool measure_dstorage_host_file(const wchar_t*, std::uint64_t) noexcept { return false; }
bool measure_dstorage_upload(const wchar_t*, std::uint64_t) noexcept { return false; }
#endif

void trace_report() {
    print_trace_report();
}

// Public wrapper for pipelined multi-layer decode
bool layer_decode_pipeline(const LayerDecodeParams* layers, std::size_t num_layers,
                           const float* input, float* output,
                           const float* cos, const float* sin, std::size_t pairs,
                           std::size_t hidden, std::size_t heads, std::size_t kv_heads,
                           std::size_t head_dim, std::size_t ffn_rows, float epsilon) noexcept {
    if (!layers || !input || !output || num_layers == 0 || num_layers > 64) {
        return false;
    }
    State& s = state();
    std::lock_guard<std::mutex> lock(s.mutex);
    if (!init_locked(s)) {
        return false;
    }
    return layer_decode_pipeline(layers, num_layers, input, output,
                                 cos, sin, pairs, hidden, heads, kv_heads,
                                 head_dim, ffn_rows, epsilon);
}

bool init() noexcept {
    if (!opted_in()) {
        return false;
    }
    State& s = state();
    std::lock_guard<std::mutex> lock(s.mutex);
    const char* trace = std::getenv("ZEN_D3D12_TRACE");
    s.trace = trace && trace[0] == '1';
    // The timestamp calibration bench needs the query heap that only the trace flag
    // creates. Implying trace here keeps it from silently reporting zero samples.
    if (const char* gputs = std::getenv("ZEN_D3D12_BENCH_GPUTS"); gputs && gputs[0] == '1') {
        s.trace = true;
    }
    const char* no_readback = std::getenv("ZEN_D3D12_NO_READBACK");
    s.no_readback = no_readback && no_readback[0] == '1';
    return init_locked(s);
}

void shutdown() noexcept {
    State& s = state();
    std::lock_guard<std::mutex> lock(s.mutex);
    if (s.ready) {
        wait_gpu(s);
    }
    // The lock-free readiness word is the runtime's fast-path view of these buffers.
    // Clear it before releasing either resource, then clear all shape/residency state
    // so a later init must configure a fresh cache for its device.
    s.kv_shape.store(0, std::memory_order_release);
    s.kcache.Reset();
    s.vcache.Reset();
    s.kv_layers = s.kv_context = s.kv_heads = s.kv_head_dim = 0;
    std::vector<State::KvResidentSpan>().swap(s.kv_resident);
    clear_residency(s);  // a reload after shutdown logs its residency again
    s.ybuf.Reset();
    s.yread.Reset();
    s.stage.Reset();
    s.stage_cpu = nullptr;
    s.stage_cap = 0;
    s.xbuf.Reset();
    s.x_cap = 0;
    s.y_cap = 0;
    s.params.Reset();
    s.params_cpu = nullptr;
    s.nbuf.Reset();
    s.n_cpu = nullptr;
    s.n_cap = 0;
    s.attn_norm_dev.Reset();
    s.attn_norm_cap = 0;
    // Every device-created object must go, and every cached size must go with it:
    // leaving f_cap/w_cap set while the buffer is released would let a later init
    // reuse a scratch buffer that belongs to the destroyed device.
    s.pso_gemv.Reset();
    s.pso_gemm.Reset();
    s.pso_gemm_q4k.Reset();
    s.pso_gemm_q1_0.Reset();
    s.pso_gemm_q6_k.Reset();
    s.pso_gemm_v2.Reset();
    s.pso_gemm_v3.Reset();
    s.pso_gemm_t.Reset();
    s.pso_gemm_rt.Reset();
    s.pso_gemm_fused.Reset();
    s.pso_gemm_dp4a.Reset();
    s.pso_gemm_i8.Reset();
    s.pso_gemm_i8_split.Reset();
    s.pso_gemm_i8_reduce.Reset();
    s.pso_gemm_i8_pq.Reset();
    s.pso_gemm_i8_prep.Reset();
    s.gemm_partials.Reset();
    s.gemm_partials_cap = 0;
    s.gemm_xprep.Reset();
    s.gemm_xprep_cap = 0;
    s.pso_gemv_dp4a.Reset();
    s.pso_quantize_acts.Reset();
    s.pso_rope.Reset();
    s.pso_rope_prefill.Reset();
    s.pso_attn.Reset();
    s.pso_attn2.Reset();
    s.pso_silu.Reset();
    s.pso_rms.Reset();
    s.pso_qknorm.Reset();
    s.pso_rms_fuse.Reset();
    s.pso_silu_fuse.Reset();
    s.pso_attn_fuse.Reset();
    s.pso_addn.Reset();
    s.pso_flash_attn.Reset();
    s.pso_flash_tile.Reset();
    s.pso_flash_keys.Reset();
    s.pso_flash_keys64.Reset();
    s.fbuf.Reset();
    s.f_cap = 0;
    s.wbuf.Reset();
    s.w_cap = 0;
    s.w_cpu = nullptr;
    s.ts_heap.Reset();
    s.ts_read.Reset();
    s.ts_freq = 0;
    s.root.Reset();
    if (s.copy_fence_event) {
        CloseHandle(s.copy_fence_event);
        s.copy_fence_event = nullptr;
    }
    s.copy_fence.Reset();
    s.copy_list.Reset();
    s.copy_allocator.Reset();
    s.copy_queue.Reset();
    if (s.fence_event) {
        CloseHandle(s.fence_event);
        s.fence_event = nullptr;
    }
    s.fence.Reset();
    s.list.Reset();
    s.allocator.Reset();
    s.queue.Reset();
    s.device.Reset();
    s.ready = false;
    // A failed init latches this; clearing it here is what makes shutdown() a real
    // reset instead of a one-way trip into permanent failure.
    s.failed = false;
    s.trace = false;
    s.no_readback = false;
}

struct SiluParams {
    std::uint32_t count;
    std::uint32_t pad0;
    std::uint32_t pad1;
    std::uint32_t pad2;
};

// gate -> up -> SiLU -> down, all in one command list. The activation never leaves
// the device, so this replaces two submissions (each carrying ~70us of fixed cost)
// with one.
bool gemv_ffn_locked(State& s, const std::uint8_t* gate_w, const std::uint8_t* up_w,
                     const std::uint8_t* down_w, const float* x, float* y,
                     std::size_t ffn_rows, std::size_t columns, std::size_t out_rows) {
    if (ffn_rows == 0 || out_rows == 0 || columns % kElemsPerBlock != 0) {
        return false;
    }
    // Same F-09 reasoning as the batched path: each lookup may evict what the previous
    // one just inserted, so keep refcounted handles instead of raw entry pointers.
    ComPtr<ID3D12Resource> gate_q, up_q, down_q;
    std::uint64_t gate_s{}, up_s{}, down_s{};
    if (WeightEntry* e = lookup_weights(s, gate_w, ffn_rows, columns)) {
        gate_q = e->quants;
        gate_s = e->scales_va;
    } else {
        return false;
    }
    if (WeightEntry* e = lookup_weights(s, up_w, ffn_rows, columns)) {
        up_q = e->quants;
        up_s = e->scales_va;
    } else {
        return false;
    }
    if (WeightEntry* e = lookup_weights(s, down_w, out_rows, ffn_rows)) {
        down_q = e->quants;
        down_s = e->scales_va;
    } else {
        return false;
    }

    const std::uint64_t align = 256u;
    const std::uint64_t row_span = (ffn_rows * sizeof(float) + align - 1) & ~(align - 1);
    const std::uint64_t out_span = (out_rows * sizeof(float) + align - 1) & ~(align - 1);
    const std::uint64_t off_up = row_span;
    const std::uint64_t off_down = row_span + row_span;
    if (!reserve_scratch(s, columns * sizeof(float), off_down + out_span)) {
        return false;
    }

    const std::size_t f_bytes = ffn_rows * sizeof(float);
    if (f_bytes > s.f_cap) {
        s.fbuf.Reset();
        s.fbuf = create_buffer(s.device.Get(), f_bytes, D3D12_HEAP_TYPE_DEFAULT,
                               D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                               D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS);
        if (!s.fbuf) {
            s.f_cap = 0;
            return false;
        }
        s.f_cap = f_bytes;
    }

    std::memcpy(s.x_cpu, x, columns * sizeof(float));

    auto* base = static_cast<std::uint8_t*>(s.params_cpu);
    auto write_gemv = [&](std::size_t slot, std::size_t rows, std::size_t cols) {
        auto* params = reinterpret_cast<GemvParams*>(base + 512 + 256 * slot);
        params->rows = static_cast<std::uint32_t>(rows);
        params->blocks_per_row = static_cast<std::uint32_t>(cols / kElemsPerBlock);
        params->rows_per_group = kRowsPerGroup;
        params->reserved = 0;
    };
    write_gemv(0, ffn_rows, columns);
    write_gemv(1, ffn_rows, columns);
    write_gemv(2, out_rows, ffn_rows);
    auto* silu = reinterpret_cast<SiluParams*>(base + 512 + 256 * 3);
    silu->count = static_cast<std::uint32_t>(ffn_rows);
    silu->pad0 = silu->pad1 = silu->pad2 = 0;

    const UINT ffn_groups = static_cast<UINT>((ffn_rows + kRowsPerGroup - 1) / kRowsPerGroup);
    const UINT out_groups = static_cast<UINT>((out_rows + kRowsPerGroup - 1) / kRowsPerGroup);
    const UINT silu_groups = static_cast<UINT>((ffn_rows + 255) / 256);
    const std::uint64_t params_base = s.params->GetGPUVirtualAddress();
    const std::uint64_t y_base = s.ybuf->GetGPUVirtualAddress();

    s.allocator->Reset();
    s.list->Reset(s.allocator.Get(), s.pso_gemv.Get());
    s.list->SetComputeRootSignature(s.root.Get());
    if (s.trace) {
        s.list->EndQuery(s.ts_heap.Get(), D3D12_QUERY_TYPE_TIMESTAMP, 0);
    }

    s.list->SetComputeRootConstantBufferView(0, params_base + 512);
    s.list->SetComputeRootShaderResourceView(1, gate_q->GetGPUVirtualAddress());
    s.list->SetComputeRootShaderResourceView(2, gate_s);
    s.list->SetComputeRootShaderResourceView(3, s.xbuf->GetGPUVirtualAddress());
    s.list->SetComputeRootUnorderedAccessView(5, y_base);
    s.list->Dispatch(ffn_groups, 1, 1);

    s.list->SetComputeRootConstantBufferView(0, params_base + 512 + 256);
    s.list->SetComputeRootShaderResourceView(1, up_q->GetGPUVirtualAddress());
    s.current_comp = Comp::FfnUpDown;
    s.list->SetComputeRootShaderResourceView(2, up_s);
    s.list->SetComputeRootUnorderedAccessView(5, y_base + off_up);
    s.list->Dispatch(ffn_groups, 1, 1);

    // The SiLU kernel reads the two matvec results as shader resources.
    transition(s, s.ybuf.Get(), D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
               D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
    s.list->SetPipelineState(s.pso_silu.Get());
    s.list->SetComputeRootConstantBufferView(0, params_base + 512 + 256 * 3);
    s.list->SetComputeRootShaderResourceView(1, y_base);
    s.list->SetComputeRootShaderResourceView(2, y_base + off_up);
    s.list->SetComputeRootUnorderedAccessView(5, s.fbuf->GetGPUVirtualAddress());
    s.list->Dispatch(silu_groups, 1, 1);
    transition(s, s.fbuf.Get(), D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
               D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
    transition(s, s.ybuf.Get(), D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
               D3D12_RESOURCE_STATE_UNORDERED_ACCESS);

    s.list->SetPipelineState(s.pso_gemv.Get());
    s.list->SetComputeRootConstantBufferView(0, params_base + 512 + 256 * 2);
    s.list->SetComputeRootShaderResourceView(1, down_q->GetGPUVirtualAddress());
    s.list->SetComputeRootShaderResourceView(2, down_s);
    s.list->SetComputeRootShaderResourceView(3, s.fbuf->GetGPUVirtualAddress());
    s.list->SetComputeRootUnorderedAccessView(5, y_base + off_down);
    s.list->Dispatch(out_groups, 1, 1);

    if (s.trace) {
        s.list->EndQuery(s.ts_heap.Get(), D3D12_QUERY_TYPE_TIMESTAMP, 1);
    }

    transition(s, s.ybuf.Get(), D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
               D3D12_RESOURCE_STATE_COPY_SOURCE);
    s.list->CopyBufferRegion(s.yread.Get(), 0, s.ybuf.Get(), off_down, out_rows * sizeof(float));
    transition(s, s.ybuf.Get(), D3D12_RESOURCE_STATE_COPY_SOURCE,
               D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
    if (s.trace) {
        s.list->EndQuery(s.ts_heap.Get(), D3D12_QUERY_TYPE_TIMESTAMP, 2);
        s.list->ResolveQueryData(s.ts_heap.Get(), D3D12_QUERY_TYPE_TIMESTAMP, 0, 3,
                                 s.ts_read.Get(), 0);
    }
    s.list->Close();

    const std::uint64_t ffn_mark = s.stats.wait_us;
    if (!execute_and_wait(s)) {
        return false;
    }
    s.stats.ffn_wait_us += s.stats.wait_us - ffn_mark;
    accumulate_gpu_us(s, s.stats.ffn_gpu_us, 0, 1);
    accumulate_gpu_us(s, s.stats.ffn_copy_us, 1, 2);
    {
        std::uint64_t dev = 0;
        accumulate_gpu_us(s, dev, 0, 1);
        note_dev(s, Comp::FfnUpDown, dev);
    }

    void* mapped = nullptr;
    const D3D12_RANGE read_range{0, out_rows * sizeof(float)};
    if (FAILED(s.yread->Map(0, &read_range, &mapped))) {
        return false;
    }
    std::memcpy(y, mapped, out_rows * sizeof(float));
    const D3D12_RANGE written{0, 0};
    s.yread->Unmap(0, &written);
    s.stats.dispatches += 4;
    ++s.stats.batches;
    return true;
}

bool gemv_q8_0_batch(const float* x, const GemvTask* tasks, std::size_t count) noexcept {
    if (count < 2) {
        return false;
    }
    std::size_t work = 0;
    for (std::size_t i = 0; i < count; ++i) {
        work += tasks[i].rows * tasks[i].columns;
    }
    if (work < kMinElements) {
        return false;
    }
    State& s = state();
    std::lock_guard<std::mutex> lock(s.mutex);
    if (!init_locked(s)) {
        return false;
    }
    if (!gemv_batch_locked(s, x, tasks, count)) {
        ++s.stats.fallbacks;
        return false;
    }
    return true;
}

struct AddnParams {
    std::uint32_t count;
    std::uint32_t pad0;
    std::uint32_t pad1;
    std::uint32_t pad2;
};

// Element-wise out = a + b. The two operands arrive through the two upload buffers
// already used for activations and small vectors, so no new residency is needed.
bool addn_locked(State& s, const float* a, const float* b, float* out, std::size_t count) {
    if (!count) {
        return false;
    }
    const std::size_t bytes = count * sizeof(float);
    if (!reserve_scratch(s, bytes, bytes)) {
        return false;
    }
    std::memcpy(s.x_cpu, a, bytes);

    if (bytes > s.w_cap) {
        s.wbuf.Reset();
        s.wbuf = create_buffer(s.device.Get(), bytes, upload_heap_type(),
                               upload_heap_state());
        if (!s.wbuf || FAILED(s.wbuf->Map(0, nullptr, &s.w_cpu))) {
            s.w_cap = 0;
            return false;
        }
        s.w_cap = bytes;
    }
    std::memcpy(s.w_cpu, b, bytes);

    // Offset 768 is outside both the lone-matvec slot (0) and the gemm/rms slot (256),
    // so a residual add never aliases parameters of another in-flight shape.
    s.current_comp = Comp::Residual;
    constexpr std::uint64_t kAddnParamOffset = 768;
    auto* params =
        reinterpret_cast<AddnParams*>(static_cast<std::uint8_t*>(s.params_cpu) + kAddnParamOffset);
    params->count = static_cast<std::uint32_t>(count);
    params->pad0 = params->pad1 = params->pad2 = 0;

    const UINT groups = static_cast<UINT>((count + 255) / 256);

    s.allocator->Reset();
    s.list->Reset(s.allocator.Get(), s.pso_addn.Get());
    s.list->SetComputeRootSignature(s.root.Get());
    s.list->SetComputeRootConstantBufferView(0, s.params->GetGPUVirtualAddress() + kAddnParamOffset);
    s.list->SetComputeRootShaderResourceView(1, s.xbuf->GetGPUVirtualAddress());
    s.list->SetComputeRootShaderResourceView(2, s.wbuf->GetGPUVirtualAddress());
    s.list->SetComputeRootUnorderedAccessView(5, s.ybuf->GetGPUVirtualAddress());
    if (s.trace) {
        s.list->EndQuery(s.ts_heap.Get(), D3D12_QUERY_TYPE_TIMESTAMP, 0);
    }
    s.list->Dispatch(groups, 1, 1);
    if (s.trace) {
        s.list->EndQuery(s.ts_heap.Get(), D3D12_QUERY_TYPE_TIMESTAMP, 1);
        s.list->ResolveQueryData(s.ts_heap.Get(), D3D12_QUERY_TYPE_TIMESTAMP, 0, 2,
                                 s.ts_read.Get(), 0);
    }

    transition(s, s.ybuf.Get(), D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
               D3D12_RESOURCE_STATE_COPY_SOURCE);
    s.list->CopyBufferRegion(s.yread.Get(), 0, s.ybuf.Get(), 0, bytes);
    transition(s, s.ybuf.Get(), D3D12_RESOURCE_STATE_COPY_SOURCE,
               D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
    s.list->Close();

    if (!execute_and_wait(s)) {
        return false;
    }

    void* mapped = nullptr;
    const D3D12_RANGE read_range{0, bytes};
    if (FAILED(s.yread->Map(0, &read_range, &mapped))) {
        return false;
    }
    if (s.trace) {
        std::uint64_t dev = 0;
        accumulate_gpu_us(s, dev, 0, 1);
        note_dev(s, Comp::Residual, dev);
    }
    std::memcpy(out, mapped, bytes);
    const D3D12_RANGE written{0, 0};
    s.yread->Unmap(0, &written);
    ++s.stats.dispatches;
    return true;
}

struct RmsParams {
    std::uint32_t count;
    std::uint32_t rows;
    float epsilon;
    std::uint32_t pad;
};

// Matches rope.hlsl's cbuffer. `pairs` is rotary_dim/2; the field is not called
// `half` because that is a reserved HLSL type and shadowing it breaks the shader.
struct RopeParams {
    std::uint32_t heads;
    std::uint32_t head_dim;
    std::uint32_t pairs;
    std::uint32_t pad0;
};

namespace {
// Parameter slots. 1024/1280 sit clear of the lone-matvec slot (0), the gemm/rms slot
// (256), the addn slot (768) and both fused-FFN slots (>= 2560), so no two in-flight
// shapes ever alias the same bytes of the parameter buffer.
constexpr std::uint64_t kRopeParamOffset = 1024;
constexpr std::uint64_t kRopeParamOffset2 = 1536;  // second rope dispatch (k)
// DP4A decode activation-quant params: four 256B slots, one per matvec site group
// (QKV input, o input, gate/up input, down input). Upload-heap CBVs are read at
// execution time, not record time, so each distinct (rows, cols) group writes its
// OWN slot at record time: a single shared slot would make every dispatch use the
// LAST written values. These sit clear of the pipeline whole-layer slots (4096+),
// rope (1024/1536), attention (1280) and the pipeline per-layer attn slots
// (8192+). The only other users of 1792/2048/2304/2560 are the batch paths
// (512+256*i, i=5..7) and the fused-FFN addn pair (2560/2816), which are separate
// submissions serialized under the same mutex after a full fence wait, so
// sequential reuse across paths is safe.
constexpr std::uint64_t kQActQkv = 1792;
constexpr std::uint64_t kQActO = 2048;
constexpr std::uint64_t kQActGu = 2304;
constexpr std::uint64_t kQActDown = 2560;
}  // namespace

// Rotary position embedding applied on the device to q or k.
//
// The cos/sin table is evaluated on the host and uploaded. The CPU path builds it with
// std::pow/cos/sin in double-promoted arithmetic; recomputing it with powf/cosf here
// would differ in the last bits and could flip a sampled id, so the kernel only
// rotates. Both tables share one upload buffer, with the sin table pushed to a
// 256-byte boundary because that is what a root SRV wants for its base address.
bool rope_locked(State& s, const float* x, const float* cos, const float* sin, float* out,
                 std::size_t heads, std::size_t head_dim, std::size_t pairs,
                 bool interleaved_pairs) {
    if (!heads || !head_dim || !pairs || pairs * 2 > head_dim) {
        return false;
    }
    const std::size_t bytes = heads * head_dim * sizeof(float);
    if (!reserve_scratch(s, bytes, bytes)) {
        return false;
    }
    std::memcpy(s.x_cpu, x, bytes);

    const std::size_t tab_bytes = pairs * sizeof(float);
    const std::size_t sin_off = (tab_bytes + 255u) & ~std::size_t{255u};
    const std::size_t w_bytes = sin_off + tab_bytes;
    if (w_bytes > s.w_cap) {
        s.wbuf.Reset();
        s.wbuf = create_buffer(s.device.Get(), w_bytes, upload_heap_type(),
                               upload_heap_state());
        if (!s.wbuf || FAILED(s.wbuf->Map(0, nullptr, &s.w_cpu))) {
            s.w_cap = 0;
            return false;
        }
        s.w_cap = w_bytes;
    }
    std::memcpy(s.w_cpu, cos, tab_bytes);
    std::memcpy(static_cast<std::uint8_t*>(s.w_cpu) + sin_off, sin, tab_bytes);

    auto* params =
        reinterpret_cast<RopeParams*>(static_cast<std::uint8_t*>(s.params_cpu) + kRopeParamOffset);
    params->heads = static_cast<std::uint32_t>(heads);
    params->head_dim = static_cast<std::uint32_t>(head_dim);
    params->pairs = static_cast<std::uint32_t>(pairs);
    // pad0 carries the pairing layout the shader pairs elements with:
    // 0 = NeoX half-split (i with i + pairs), 1 = llama NORM (2i with 2i+1).
    params->pad0 = interleaved_pairs ? 1u : 0u;

    // One thread per output element: the kernel covers the whole head and copies the
    // dimensions past rotary_dim through, so the grid is heads * head_dim.
    const UINT groups = static_cast<UINT>((heads * head_dim + 255) / 256);

    s.allocator->Reset();
    s.list->Reset(s.allocator.Get(), s.pso_rope.Get());
    s.list->SetComputeRootSignature(s.root.Get());
    s.list->SetComputeRootConstantBufferView(0, s.params->GetGPUVirtualAddress() +
                                                    kRopeParamOffset);
    s.list->SetComputeRootShaderResourceView(1, s.xbuf->GetGPUVirtualAddress());
    s.list->SetComputeRootShaderResourceView(2, s.wbuf->GetGPUVirtualAddress());
    s.list->SetComputeRootShaderResourceView(3, s.wbuf->GetGPUVirtualAddress() + sin_off);
    s.list->SetComputeRootUnorderedAccessView(5, s.ybuf->GetGPUVirtualAddress());

    s.current_comp = Comp::Norms;
    s.list->Dispatch(groups, 1, 1);

    transition(s, s.ybuf.Get(), D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
               D3D12_RESOURCE_STATE_COPY_SOURCE);
    s.list->CopyBufferRegion(s.yread.Get(), 0, s.ybuf.Get(), 0, bytes);
    transition(s, s.ybuf.Get(), D3D12_RESOURCE_STATE_COPY_SOURCE,
               D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
    s.list->Close();

    if (!execute_and_wait(s)) {
        return false;
    }

    void* mapped = nullptr;
    const D3D12_RANGE read_range{0, bytes};
    if (FAILED(s.yread->Map(0, &read_range, &mapped))) {
        return false;
    }
    std::memcpy(out, mapped, bytes);
    const D3D12_RANGE written{0, 0};
    s.yread->Unmap(0, &written);
    ++s.stats.dispatches;
    return true;
}

bool rope_apply(const float* x, const float* cos, const float* sin, float* out,
                std::size_t heads, std::size_t head_dim, std::size_t pairs,
                bool interleaved_pairs) noexcept {
    State& s = state();
    std::lock_guard<std::mutex> lock(s.mutex);
    if (!init_locked(s)) {
        return false;
    }
    if (!rope_locked(s, x, cos, sin, out, heads, head_dim, pairs, interleaved_pairs)) {
        ++s.stats.fallbacks;
        return false;
    }
    return true;
}

// Matches rope_prefill.hlsl's cbuffer exactly. Eight dwords (32 bytes) so the
// struct stays whole inside one 256B param slot; tokens is the grid's T axis.
struct RopePrefillParams {
    std::uint32_t heads;
    std::uint32_t head_dim;
    std::uint32_t pairs;
    std::uint32_t pad0;
    std::uint32_t tokens;
    std::uint32_t pad1;
    std::uint32_t pad2;
    std::uint32_t pad3;
};

// Batched prefill clone of rope_locked: same staging (xbuf -> dispatch -> yread),
// same root signature/slots, same table upload through wbuf, but the grid and the
// table index carry a token axis. Kept SEPARATE from rope_locked on purpose: decode
// rope (rope.hlsl, [heads,head_dim] grid, single table) is bit-identical and
// untouched; the only new risk surface is this function and its shader.
bool rope_prefill_locked(State& s, const float* x, const float* cos, const float* sin,
                         float* out, std::size_t tokens, std::size_t heads,
                         std::size_t head_dim, std::size_t pairs,
                         bool interleaved_pairs) {
    if (!tokens || !heads || !head_dim || !pairs || pairs * 2 > head_dim) {
        return false;
    }
    if (!s.pso_rope_prefill) {
        return false;
    }
    // Guard the 32-bit dispatch math and the persistent scratch: a prefill of
    // tokens*heads*head_dim floats above 64 MB would force a 64 MB xbuf/ybuf
    // growth for a rotation, so fall back to the CPU loop instead. Real Llama-3.2-1B
    // prefill is 1 MB (Q) / 256 KB (K) at T=128; the cap is generous yet bounded.
    const std::uint64_t total = static_cast<std::uint64_t>(tokens) * heads * head_dim;
    if (total > (64ull * 1024 * 1024) / sizeof(float)) {
        return false;
    }
    const std::size_t bytes = static_cast<std::size_t>(total) * sizeof(float);
    if (!reserve_scratch(s, bytes, bytes)) {
        return false;
    }
    std::memcpy(s.x_cpu, x, bytes);

    // Tables are token-major [tokens * pairs]; both must share one upload buffer
    // with the sin half 256-byte aligned (root-SRV base-address requirement).
    const std::size_t tab_floats = tokens * pairs;
    const std::size_t tab_bytes = tab_floats * sizeof(float);
    const std::size_t sin_off = (tab_bytes + 255u) & ~std::size_t{255u};
    const std::size_t w_bytes = sin_off + tab_bytes;
    if (w_bytes > s.w_cap) {
        s.wbuf.Reset();
        s.wbuf = create_buffer(s.device.Get(), w_bytes, upload_heap_type(),
                               upload_heap_state());
        if (!s.wbuf || FAILED(s.wbuf->Map(0, nullptr, &s.w_cpu))) {
            s.w_cap = 0;
            return false;
        }
        s.w_cap = w_bytes;
    }
    std::memcpy(s.w_cpu, cos, tab_bytes);
    std::memcpy(static_cast<std::uint8_t*>(s.w_cpu) + sin_off, sin, tab_bytes);

    auto* params =
        reinterpret_cast<RopePrefillParams*>(static_cast<std::uint8_t*>(s.params_cpu) + kRopeParamOffset);
    params->heads = static_cast<std::uint32_t>(heads);
    params->head_dim = static_cast<std::uint32_t>(head_dim);
    params->pairs = static_cast<std::uint32_t>(pairs);
    params->pad0 = interleaved_pairs ? 1u : 0u;
    params->tokens = static_cast<std::uint32_t>(tokens);
    params->pad1 = params->pad2 = params->pad3 = 0;

    // One thread per output element across the whole [tokens, heads, head_dim]
    // tensor; the kernel decodes (token, head, dim) and copies dims past
    // rotary_dim through, exactly like rope.hlsl.
    const UINT groups = static_cast<UINT>((total + 255) / 256);

    s.allocator->Reset();
    s.list->Reset(s.allocator.Get(), s.pso_rope_prefill.Get());
    s.list->SetComputeRootSignature(s.root.Get());
    s.list->SetComputeRootConstantBufferView(0, s.params->GetGPUVirtualAddress() +
                                                    kRopeParamOffset);
    s.list->SetComputeRootShaderResourceView(1, s.xbuf->GetGPUVirtualAddress());
    s.list->SetComputeRootShaderResourceView(2, s.wbuf->GetGPUVirtualAddress());
    s.list->SetComputeRootShaderResourceView(3, s.wbuf->GetGPUVirtualAddress() + sin_off);
    s.list->SetComputeRootUnorderedAccessView(5, s.ybuf->GetGPUVirtualAddress());

    s.current_comp = Comp::Norms;
    s.list->Dispatch(groups, 1, 1);

    transition(s, s.ybuf.Get(), D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
               D3D12_RESOURCE_STATE_COPY_SOURCE);
    s.list->CopyBufferRegion(s.yread.Get(), 0, s.ybuf.Get(), 0, bytes);
    transition(s, s.ybuf.Get(), D3D12_RESOURCE_STATE_COPY_SOURCE,
               D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
    s.list->Close();

    if (!execute_and_wait(s)) {
        return false;
    }

    void* mapped = nullptr;
    const D3D12_RANGE read_range{0, bytes};
    if (FAILED(s.yread->Map(0, &read_range, &mapped))) {
        return false;
    }
    std::memcpy(out, mapped, bytes);
    const D3D12_RANGE written{0, 0};
    s.yread->Unmap(0, &written);
    ++s.stats.dispatches;
    return true;
}

bool rope_apply_prefill(const float* x, const float* cos, const float* sin, float* out,
                        std::size_t tokens, std::size_t heads, std::size_t head_dim,
                        std::size_t pairs, bool interleaved_pairs) noexcept {
    State& s = state();
    std::lock_guard<std::mutex> lock(s.mutex);
    if (!init_locked(s)) {
        return false;
    }
    if (!rope_prefill_locked(s, x, cos, sin, out, tokens, heads, head_dim, pairs,
                             interleaved_pairs)) {
        ++s.stats.fallbacks;
        return false;
    }
    return true;
}

// ---------------------------------------------------------------------------
// Prefill attention front half in ONE submission: QKV GEMM -> qk RMS-norm -> RoPE
// -> KV cache append, entirely over device scratch.
//
// Before this, each of those four stages was its own submission and each bounced its
// activation through host RAM: the QKV GEMM read q/k/v back, prefill rope uploaded q
// and k and read them down again, and the KV append re-uploaded the same roped rows -
// four synchronous fences and ~10 MB of avoidable traffic per layer at T=512.
//
// q, k and v still come back to the host, because flash attention takes Q from the
// host and the runtime keeps host K/V for its CPU fallback; the rotations and the
// cache write happen on the device. The kernels are the ones decode already uses -
// qk_norm.hlsl aliased through UAV slots 5/6, rope_prefill.hlsl reading raw VAs - so
// this adds no shader and no new arithmetic, only the batching.
//
// The caller must only take this path when there are no attention biases, no ALiBi,
// no sliding window, Q8_0 projections, and a device KV cache sized for this layer.
// ---------------------------------------------------------------------------
// Parameter slots the FFN half writes into the shared parameter buffer. Every CBV is
// read at execution, so two dispatches in one command list may never share a slot: the
// single-submission path hands in the standalone layout shifted past the attention
// half's slots (flash 0, rope 1280/1536, QKV 3072/3328/3584, qk norm 7680/7936).
struct FfnSlots {
    std::uint64_t gemm_base = 1024;  // four GEMMs at gemm_base + 256*i
    std::uint64_t rms = 256;
    std::uint64_t silu = 3072;
    std::uint64_t addn0 = 2560;
    std::uint64_t addn1 = 2816;
};

// Everything the FFN half needs once its inputs are staged and its scratch reserved.
// Splitting "plan" (validate, stage, reserve, write params) from "record" (dispatches)
// is what lets the fused attention front reserve the FFN scratch BEFORE it records any
// binding, then append the FFN dispatches to the command list it already opened.
struct FfnPrefillPlan {
    ComPtr<ID3D12Resource> ao_q, g_q, u_q, d_q;
    std::uint64_t ao_s{}, g_s{}, u_s{}, d_s{};
    std::uint64_t a_t0{}, a_h2{}, a_f{}, a_fin{};
    std::uint64_t b_h1{}, b_g{}, b_u{}, b_d{};
    // Device VA of the residual rows (B.h1 = A.t0 + x): the merged front's staged copy
    // when it already has one, otherwise this plan's own upload buffer.
    std::uint64_t x_src{};
    // Offset of this layer's norm weight inside the shared upload buffer. A carried list
    // cannot reuse one slot: the weight changes per layer and is read at execution.
    std::uint64_t n_src{};
    // Whether the record copies the finished residual into the readback buffer. False
    // while the layer chain keeps it on the device.
    bool copy_out{true};
    FfnSlots slots;
    std::size_t tokens{}, hidden{}, attn_width{}, ffn_rows{}, x_bytes{};
    std::uint32_t groups_hidden{}, groups_ffn{}, gemm_groups_y{};
    std::uint32_t addn_groups{}, silu_groups{};
    ID3D12PipelineState* gemm_pso{};
    bool attn_on_device{};
    // Split-K i8 (ZEN_D3D12_GEMM_I8_SPLITK, tokens >= 512): each FFN projection runs as
    // `splits` K groups writing a [split][token][row] partial tile, then one reduction
    // sums them. gemm_pso is the split build in that case and reduce_pso does the sum.
    bool split{};
    std::uint32_t splits{};
    // The split build is a SEPARATE PSO: gemm_pso stays the plain i8 kernel, and a stage
    // that is not split must run it. Dispatching the split kernel with z = 1 would sum
    // only its first K group - a wrong answer that looks like a fast one.
    ID3D12PipelineState* split_pso{};
    ID3D12PipelineState* reduce_pso{};
    std::uint64_t partials_va{};
};

bool ffn_prefill_plan_locked(State& s, const std::uint8_t* attn_out_w,
                             const std::uint8_t* gate_w, const std::uint8_t* up_w,
                             const std::uint8_t* down_w, const float* norm_weight,
                             const float* x, const float* attn_out, std::size_t tokens,
                             std::size_t hidden, std::size_t attn_width,
                             std::size_t ffn_rows, float epsilon, bool attn_on_device,
                             bool x_pre_staged, const FfnSlots& slots, FfnPrefillPlan& plan,
                             std::size_t stage_slab = 0, std::size_t stage_slabs = 1);
void ffn_prefill_record_locked(State& s, const FfnPrefillPlan& plan);

// Brings the caller's residual rows up to date from the device copy. Only the paths that
// still compute on the host need it: a declined front, the host FFN half, the end of the
// prefill. When the merged chain keeps the residual resident this is skipped entirely.
// ZEN_D3D12_PREFILL_ONE_SUBMIT=1 carries one command list across consecutive merged
// prefill layers, so several layers pay one fence instead of one each. Off by default:
// every layer is then its own submission, exactly as before.
//
// Three defects had to be fixed before two layers could share a list, all of the same
// shape - a value written per layer that earlier layers read at execution:
//   - front_tab was sized for one layer, so the second layer's growth reallocated storage
//     the first layer's recorded dispatches already bound;
//   - the FFN plan writes nbuf and stages wbuf, so the open list must be closed before any
//     staging starts, not at the plan site;
//   - flash_record_locked wrote its cbuffer to parameter slot 0, and that block carries
//     kv_cache_base: the second layer made the first attend over its cache slice.
// Now the front table, the FFN norm weight and the flash cbuffer are slabbed per layer,
// and every layer count 1..7 reproduces the per-layer fingerprint exactly.
bool prefill_batch_enabled() {
    static const bool on = [] {
        const char* e = std::getenv("ZEN_D3D12_PREFILL_ONE_SUBMIT");
        return e && e[0] == '1';
    }();
    return on;
}
// First of the free 256B parameter slots a carried list uses for its per-layer flash
// cbuffer (5376..6912 are unused by every dispatch of a merged layer; 7168 is the fused
// LM head).
constexpr std::uint64_t kFlashBatchSlotBase = 5376;

// Slabs in the carried list before it is flushed. Bounded by the staged front table:
// eight layers of tab_total is a few hundred KB even at T=512.
// ZEN_D3D12_PREFILL_BATCH_LAYERS overrides it, which is what isolates a residency fault
// to the layer that introduces it (1 = one layer per list, the previous behaviour).
std::size_t batch_slab_limit() {
    static const std::size_t n = [] {
        const char* e = std::getenv("ZEN_D3D12_PREFILL_BATCH_LAYERS");
        if (e) {
            const long v = std::strtol(e, nullptr, 10);
            if (v >= 1 && v <= 64) return static_cast<std::size_t>(v);
        }
        // 7 is the largest slab count with a free parameter slot each: the batched flash
        // cbuffer starts at kFlashBatchSlotBase and cannot run past 7168, which the fused
        // LM head owns. Seven turns a 16-layer prefill's 16 fences into 3.
        return std::size_t(7);
    }();
    return n;
}
constexpr std::size_t kBatchSlabsMax = 64;

// Ends a carried list: close, submit, wait once. Returns false if the queue failed.
bool prefill_batch_close_locked(State& s) {
    if (!s.batch_open) return true;
    s.batch_open = false;
    s.batch_next_layer = 0;
    s.list->Close();
    return execute_and_wait(s);
}

bool prefill_residual_flush_locked(State& s) {
    // A carried list still holds this layer's residual writes. Executing it here is what
    // makes them readable, and it must happen before the allocator is reset below, which
    // would otherwise discard the recorded work while leaving the fence clear.
    if (!prefill_batch_close_locked(s)) return false;
    if (!s.prefill_resident || s.prefill_host_valid) return true;
    zen::diag::Scope sfl("prefill.res_flush", zen::diag::Phase::compute);
    if (!s.prefill_out_host || !s.ybuf || !s.yread) return false;
    const std::size_t bytes = s.prefill_res_tokens * s.prefill_res_hidden * sizeof(float);
    if (bytes == 0 || bytes > s.y_cap) return false;
    s.allocator->Reset();
    s.list->Reset(s.allocator.Get(), s.pso_addn.Get());
    s.list->SetComputeRootSignature(s.root.Get());
    transition(s, s.ybuf.Get(), D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
               D3D12_RESOURCE_STATE_COPY_SOURCE);
    s.list->CopyBufferRegion(s.yread.Get(), 0, s.ybuf.Get(), s.prefill_res_off, bytes);
    transition(s, s.ybuf.Get(), D3D12_RESOURCE_STATE_COPY_SOURCE,
               D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
    s.list->Close();
    if (!execute_and_wait(s)) return false;
    void* mapped = nullptr;
    const D3D12_RANGE read_range{0, bytes};
    if (FAILED(s.yread->Map(0, &read_range, &mapped))) return false;
    s.prefill_x_finite =
        copy_check_finite(static_cast<const float*>(mapped), s.prefill_out_host, bytes);
    const D3D12_RANGE written{0, 0};
    s.yread->Unmap(0, &written);
    s.prefill_host_valid = true;
    return true;
}

namespace {

// Residency bookkeeping for the device KV cache: which positions each layer holds.
// It sits above the prefill front because that front writes cache rows itself.
// Merge [pos, pos + n) into layer `layer`'s resident span. The span always denotes a
// contiguous range this backend has written; disjoint segments are dropped rather than
// merged, so the record can only ever under-report, never over-report.
void kv_resident_merge(State& s, std::size_t layer, std::size_t pos, std::size_t n) {
    if (layer >= s.kv_resident.size() || n == 0) {
        return;
    }
    State::KvResidentSpan& span = s.kv_resident[layer];
    if (!span.valid) {
        span.first = pos;
        span.count = n;
        span.valid = true;
        return;
    }
    const std::size_t lo = span.first;
    const std::size_t hi = span.first + span.count;  // exclusive
    const std::size_t p_hi = pos + n;                // exclusive
    if (p_hi < lo || pos > hi) {
        return;  // disjoint with a gap: keep the existing (under-reporting) span
    }
    const std::size_t new_lo = pos < lo ? pos : lo;
    const std::size_t new_hi = p_hi > hi ? p_hi : hi;
    span.first = new_lo;
    span.count = new_hi - new_lo;
}

// True when layer `layer`'s span covers [first, first + count).
bool kv_resident_covers(State& s, std::size_t layer, std::size_t first, std::size_t count) {
    if (layer >= s.kv_resident.size()) {
        return false;
    }
    const State::KvResidentSpan& span = s.kv_resident[layer];
    if (!span.valid || first < span.first || first - span.first > span.count) {
        return false;
    }
    return count <= span.count - (first - span.first);
}

}  // namespace

bool attn_prefill_front_locked(State& s, const float* x, const float* norm_weight,
                               std::size_t hidden,
                               const std::uint8_t* q_w, const std::uint8_t* k_w,
                               const std::uint8_t* v_w, std::size_t q_width,
                               std::size_t kv_width, const float* q_norm,
                               const float* k_norm, std::size_t tokens,
                               std::size_t heads,
                               std::size_t kv_heads, std::size_t head_dim,
                               std::size_t pairs, bool interleaved, const float* cos,
                               const float* sin, std::size_t layer,
                               std::size_t start_pos, float epsilon, float inv_scale,
                               const PrefillFfn* ffn) {
    if (!x || !norm_weight || !q_w || !k_w || !v_w) return false;
    if (!cos || !sin) return false;
    if (!tokens || !hidden || !q_width || !kv_width) return false;
    if (!heads || !kv_heads || !head_dim || !pairs) return false;
    if (q_width != heads * head_dim || kv_width != kv_heads * head_dim) return false;
    if (head_dim > 128 || heads > 64 || kv_heads > 16) return false;
    if ((q_norm == nullptr) != (k_norm == nullptr)) return false;
    if (!s.kcache || !s.vcache || layer >= s.kv_layers) return false;
    if (start_pos + tokens > s.kv_context) return false;
    if (hidden % kElemsPerBlock || q_width % kElemsPerBlock || kv_width % kElemsPerBlock) {
        return false;
    }
    if (!gemm_opted_in()) return false;
    const bool use_qk = q_norm != nullptr && s.pso_qknorm != nullptr;
    if (!s.pso_rope_prefill) return false;
    // The chain now starts with the attention RMS norm, so its kernel is required.
    if (!s.pso_rms) return false;
    // The flash dispatch joins this list, so its own preconditions are this function's
    // preconditions: without them the whole chain declines and the caller keeps the
    // host path rather than getting attention that never ran.
    if (!s.pso_flash_attn || !s.kcache || !s.vcache) return false;
    if (kv_heads != s.kv_heads || head_dim != s.kv_head_dim) return false;
    if (tokens > 2048) return false;

    // Kernel choice mirrors gemm_batch_locked, so the fused front runs exactly the
    // arithmetic of the three separate calls it replaces.
    const bool use_i8 = gemm_i8_enabled() && s.pso_gemm_i8 != nullptr;
    const bool use_t = !use_i8 && gemm_t_enabled() && s.pso_gemm_t != nullptr;
    ID3D12PipelineState* gemm_pso = use_i8 ? s.pso_gemm_i8.Get()
                                  : use_t  ? s.pso_gemm_t.Get()
                                           : s.pso_gemm.Get();
    if (!gemm_pso) return false;

    // Take each entry's resource and scale address before the next lookup: a lookup that
    // would put residency over the budget evicts the whole map, so a WeightEntry* held
    // across one dangles. Holding the ComPtrs is what keeps the buffers this list reads
    // alive when a later lookup evicts them - the map entry is only the lookup key.
    ComPtr<ID3D12Resource> qg, kg, vg;
    std::uint64_t qsc = 0, ksc = 0, vsc = 0;
    if (WeightEntry* e = lookup_weights(s, q_w, q_width, hidden)) {
        qg = e->quants;
        qsc = e->scales_va;
    } else {
        return false;
    }
    if (WeightEntry* e = lookup_weights(s, k_w, kv_width, hidden)) {
        kg = e->quants;
        ksc = e->scales_va;
    } else {
        return false;
    }
    if (WeightEntry* e = lookup_weights(s, v_w, kv_width, hidden)) {
        vg = e->quants;
        vsc = e->scales_va;
    } else {
        return false;
    }

    auto span = [](std::uint64_t b) { return (b + 255ull) & ~255ull; };
    const std::uint64_t q_span = span(static_cast<std::uint64_t>(tokens) * q_width * 4u);
    const std::uint64_t k_span = span(static_cast<std::uint64_t>(tokens) * kv_width * 4u);
    const std::uint64_t v_span = k_span;
    const std::uint64_t total = q_span + k_span + v_span;
    // The staging is padded to one dispatch tile of the selected kernel: 128 tokens for
    // the i8 tile, 64 for the fp32 tile.
    const std::uint32_t x_tile =
        use_i8 ? kGemmTokensPerTileI8 : (use_t ? kGemmTokensPerTileT : kTokensPerTile);
    const std::size_t padded_tokens = (tokens + x_tile - 1u) / x_tile * x_tile;
    const std::size_t x_bytes = padded_tokens * hidden * sizeof(float);
    // Decide batch membership BEFORE anything is staged, and execute an open list that this
    // layer cannot join. The FFN plan below writes the norm weight into nbuf and stages
    // wbuf, and the front rewrites the front table and xbuf: every one of those is still
    // read at execution by the layers already recorded, so staging before the close hands
    // them this layer's data. That failure is silent - wrong logits, no error.
    const bool batch = prefill_batch_enabled() && ffn && ffn->keep_resident && s.batch_open &&
                       s.batch_next_layer == layer &&
                       s.batch_used_layers < batch_slab_limit() && s.prefill_resident &&
                       s.prefill_res_tokens == tokens && s.prefill_res_hidden == hidden &&
                       s.batch_tokens == tokens && s.batch_hidden == hidden;
    if (s.batch_open && !batch) {
        if (!prefill_batch_close_locked(s)) return false;
    }

    // Flash scratch first: the FFN plan validates it, and without it the very first
    // layer declines the merge (fa_out does not exist yet) and pays a second fence.
    // Neither this nor the plan touches what the plan goes on to reserve.
    const std::size_t q_bytes = tokens * q_width * sizeof(float);
    if (!ensure_flash_scratch(s, q_bytes, q_bytes)) return false;

    // Plan the FFN half BEFORE the front reserves or stages anything: planning reserves
    // the shared scratch (it may grow xbuf) and stages its own inputs into wbuf/nbuf, so
    // running it after the front staged its norm into xbuf would throw that copy away and
    // leave the QKV GEMM reading a reallocated buffer.
    FfnPrefillPlan fplan;
    if (ffn) {
        if (!ffn->attn_output_w || !ffn->gate_w || !ffn->up_w || !ffn->down_w ||
            !ffn->norm_weight || !ffn->x || !ffn->out || !ffn->ffn_rows) {
            return false;
        }
        FfnSlots slots;
        // Shifted past the attention half's slots; see FfnSlots.
        slots.gemm_base = 4096;
        slots.rms = 256;
        slots.silu = 5120;
        slots.addn0 = 2560;
        slots.addn1 = 2816;
        if (!ffn_prefill_plan_locked(s, ffn->attn_output_w, ffn->gate_w, ffn->up_w,
                                     ffn->down_w, ffn->norm_weight, ffn->x, nullptr,
                                     tokens, hidden, q_width, ffn->ffn_rows, epsilon,
                                     true, true, slots, fplan,
                                     batch ? (s.batch_used_layers % batch_slab_limit()) : 0,
                                     prefill_batch_enabled() ? batch_slab_limit() : 1)) {
            return false;
        }
        fplan.copy_out = !ffn->keep_resident;
    }

    if (!reserve_scratch(s, x_bytes, static_cast<std::size_t>(total))) return false;

    // A merged layer reads its residual straight out of device scratch when the previous
    // layer left it there, so neither a readback nor a 5.2 MB re-upload happens per
    // layer. Any other shape needs the caller's rows on the host first.
    const bool res_in = ffn && s.prefill_resident && s.prefill_res_tokens == tokens &&
                        s.prefill_res_hidden == hidden;
    if (!res_in) {
        if (!prefill_residual_flush_locked(s)) return false;
        std::memcpy(s.x_cpu, x, tokens * hidden * sizeof(float));
        if (padded_tokens > tokens) {
            std::memset(static_cast<std::uint8_t*>(s.x_cpu) + tokens * hidden * sizeof(float), 0,
                        (padded_tokens - tokens) * hidden * sizeof(float));
        }
    }
    // The rows the norm and the FFN residual add read: device scratch when chaining.
    const std::uint64_t res_va = res_in ? s.ybuf->GetGPUVirtualAddress() + s.prefill_res_off
                                       : s.xbuf->GetGPUVirtualAddress();
    if (ffn) fplan.x_src = res_va;


    // The two qk-norm rows and the two rope tables share one upload buffer: one
    // allocation and four small memcpys instead of five of each.
    const std::size_t tab_bytes = tokens * pairs * sizeof(float);
    const std::size_t wrow = static_cast<std::size_t>(span(head_dim * sizeof(float)));
    const std::size_t cos_off = 2 * wrow;
    const std::size_t sin_off = cos_off + static_cast<std::size_t>(span(tab_bytes));
    // The attention norm weight rides in the same upload buffer as the qk-norm rows
    // and the rope tables: one allocation instead of a fifth.
    const std::size_t nw_off = sin_off + static_cast<std::size_t>(span(tab_bytes));
    const std::size_t tab_total =
        nw_off + static_cast<std::size_t>(span(static_cast<std::size_t>(hidden) *
                                               sizeof(float)));
    // Local, because the shared attn_upload/attn_device helpers are defined further
    // down inside the file's anonymous namespace and this function is public.
    auto ensure_upload = [&](ComPtr<ID3D12Resource>& buf, void*& cpu, std::size_t& cap,
                             std::size_t bytes) -> bool {
        if (buf && bytes <= cap) return true;
        buf.Reset();
        cpu = nullptr;
        cap = 0;
        buf = create_buffer(s.device.Get(), bytes, upload_heap_type(), upload_heap_state());
        if (!buf || FAILED(buf->Map(0, nullptr, &cpu))) {
            buf.Reset();
            cpu = nullptr;
            return false;
        }
        cap = bytes;
        return true;
    };
    auto ensure_device = [&](ComPtr<ID3D12Resource>& buf, std::size_t& cap,
                             std::size_t bytes) -> bool {
        if (buf && bytes <= cap) return true;
        buf.Reset();
        cap = 0;
        buf = create_buffer(s.device.Get(), bytes, D3D12_HEAP_TYPE_DEFAULT,
                            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                            D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS);
        if (!buf) return false;
        cap = bytes;
        return true;
    };
    // A batched layer gets its own slab of the front table: the norm weight below is
    // rewritten by every layer at record time, and a carried list reads it at execution.
    // Sized for every slab whenever the mode is on: growing the buffer when the second
    // layer joins would reallocate storage that the first layer's recorded dispatches
    // already bind, which reads as a GPU page fault far from the real cause.
    const std::size_t slabs = batch_slab_limit();
    const std::size_t tab_off = batch ? (s.batch_used_layers % slabs) * tab_total : 0;
    const std::size_t tab_slabs = prefill_batch_enabled() ? slabs : 1;
    if (!ensure_upload(s.front_tab, s.front_tab_cpu, s.front_tab_cap, tab_total * tab_slabs))
        return false;
    auto* tab_dst = static_cast<std::uint8_t*>(s.front_tab_cpu) + tab_off;
    if (use_qk) {
        std::memcpy(tab_dst, q_norm, head_dim * sizeof(float));
        std::memcpy(tab_dst + wrow, k_norm, head_dim * sizeof(float));
    }
    std::memcpy(tab_dst + cos_off, cos, tab_bytes);
    std::memcpy(tab_dst + sin_off, sin, tab_bytes);
    std::memcpy(tab_dst + nw_off, norm_weight, hidden * sizeof(float));
    if (!ensure_device(s.front_dev, s.front_dev_cap, static_cast<std::size_t>(total))) {
        return false;
    }
    // The normed rows are padded to whole GEMM tiles and the staged tail is zeroed,
    // so the tiles read defined values past `tokens` just as they did from the host.
    if (!ensure_device(s.attn_norm_dev, s.attn_norm_cap, x_bytes)) return false;


    // Distinct 256B param slots: GEMMs 3072/3328/3584, qk-norm 7680/7936 (the slots
    // the decode path already uses), rope 1280/1536. No two dispatches in this list
    // may share a slot, because upload-heap CBVs are read at execution, not at record.
    constexpr std::uint64_t kGemmQ = 3072, kGemmK = 3328, kGemmV = 3584;
    constexpr std::uint64_t kQkQ = 7680, kQkK = 7936;
    constexpr std::uint64_t kRopeQ = 1280, kRopeK = 1536;
    // 512 is free in this list: the FFN half uses 256 (rms), 2560/2816 (addn),
    // 4096-5120 (gemm/silu) and the attention half the slots named here.
    constexpr std::uint64_t kGemmNorm = 512;
    auto* pbase = static_cast<std::uint8_t*>(s.params_cpu);
    auto fill_gemm = [&](std::uint64_t slot, std::size_t rows) {
        auto* p = reinterpret_cast<GemmParams*>(pbase + slot);
        p->rows = static_cast<std::uint32_t>(rows);
        p->blocks_per_row = static_cast<std::uint32_t>(hidden / kElemsPerBlock);
        p->token_count = static_cast<std::uint32_t>(tokens);
        p->tokens_per_tile = x_tile;
    };
    struct RmsSlot {
        std::uint32_t count;
        std::uint32_t rows;
        float epsilon;
        std::uint32_t pad;
    };
    auto* nrm = reinterpret_cast<RmsSlot*>(pbase + kGemmNorm);
    nrm->count = static_cast<std::uint32_t>(hidden);
    nrm->rows = static_cast<std::uint32_t>(padded_tokens);
    nrm->epsilon = epsilon;
    nrm->pad = 0;
    fill_gemm(kGemmQ, q_width);
    fill_gemm(kGemmK, kv_width);
    fill_gemm(kGemmV, kv_width);

    const std::uint64_t pb = s.params->GetGPUVirtualAddress();
    const std::uint64_t yv = s.ybuf->GetGPUVirtualAddress();
    const std::uint64_t av = s.front_dev->GetGPUVirtualAddress();
    const std::uint64_t tab_va = s.front_tab->GetGPUVirtualAddress() + tab_off;
    const std::uint64_t nrm_va = s.attn_norm_dev->GetGPUVirtualAddress();
    const std::uint64_t out_off[3] = {0, q_span, q_span + k_span};

    // Host cost of recording this layer's commands. The submit and fence halves are timed
    // in execute_and_wait/wait_gpu; clearing them here makes a layer that joins a carried
    // list report no submit of its own instead of inheriting the previous flush's numbers.
    s.last_submit_us = 0;
    s.last_wait_us = 0;
    const auto record_start = std::chrono::steady_clock::now();

    // Continue the carried list when this layer joins an open batch; otherwise open a new
    // one. Resetting the allocator here would discard the layers already recorded, so the
    // batch decision has to be made before the reset, not after it.
    if (!batch) {
        s.allocator->Reset();
        s.list->Reset(s.allocator.Get(), gemm_pso);
        s.list->SetComputeRootSignature(s.root.Get());
        if (prefill_batch_enabled() && ffn) {
            s.batch_open = true;
            s.batch_used_layers = 0;
            s.batch_tokens = tokens;
            s.batch_hidden = hidden;
        }
    }
    if (s.trace && !batch) {
        s.list->EndQuery(s.ts_heap.Get(), D3D12_QUERY_TYPE_TIMESTAMP, ts::kBracketOrigin);
        // The stage table's own start boundary. 0 above is the layer-bracket start and is
        // only emitted when those brackets are on, which they are not past 20 layers, so
        // reading 0 left the table silently skipped for large models. Stamped adjacent so
        // the two differ by packet spacing only.
        s.list->EndQuery(s.ts_heap.Get(), D3D12_QUERY_TYPE_TIMESTAMP, ts::kTableStart);
    }

    // 0. Attention RMS norm, in this submission: the CPU loop this replaces cost
    // ~0.47 ms/layer, and doing it here adds no fence at all.
    s.list->SetPipelineState(s.pso_rms.Get());
    s.list->SetComputeRootConstantBufferView(0, pb + kGemmNorm);
    s.list->SetComputeRootShaderResourceView(1, res_va);
    s.list->SetComputeRootShaderResourceView(2, tab_va + nw_off);
    s.list->SetComputeRootUnorderedAccessView(5, nrm_va);
    s.list->Dispatch(static_cast<UINT>(padded_tokens), 1, 1);
    uav_barrier(s, s.attn_norm_dev.Get());
    transition(s, s.attn_norm_dev.Get(), D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
               D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
    // The QKV GEMMs below inherit the PSO the list was reset with, so the norm has to
    // hand it back: leaving pso_rms bound ran all three projections through RmsNorm.
    s.list->SetPipelineState(gemm_pso);

    // 1. QKV GEMM. Each task writes a disjoint region, so no UAV barrier is needed
    // between them.
    ID3D12Resource* wres[3] = {qg.Get(), kg.Get(), vg.Get()};
    const std::uint64_t wsc[3] = {qsc, ksc, vsc};
    const std::size_t wrows[3] = {q_width, kv_width, kv_width};
    const std::uint64_t wslot[3] = {kGemmQ, kGemmK, kGemmV};
    for (int i = 0; i < 3; ++i) {
        s.list->SetComputeRootConstantBufferView(0, pb + wslot[i]);
        s.list->SetComputeRootShaderResourceView(1, wres[i]->GetGPUVirtualAddress());
        s.list->SetComputeRootShaderResourceView(2, wsc[i]);
        s.list->SetComputeRootShaderResourceView(3, nrm_va);
        // v needs no rotation, so its GEMM writes straight into the staging buffer's
        // v region: one contiguous home for q, k and v that the KV append reads and
        // flash takes Q from, with no host hop in between.
        s.list->SetComputeRootUnorderedAccessView(5, i == 2 ? av + out_off[2] : yv + out_off[i]);
        if (use_i8) {
            s.list->Dispatch(
                static_cast<UINT>((wrows[i] + kGemmRowsPerGroupI8 - 1) / kGemmRowsPerGroupI8),
                static_cast<UINT>((tokens + kGemmTokensPerTileI8 - 1) / kGemmTokensPerTileI8),
                1);
        } else if (use_t) {
            s.list->Dispatch(static_cast<UINT>((wrows[i] + 63u) / 64u),
                             static_cast<UINT>((tokens + 63u) / 64u), 1);
        } else {
            s.list->Dispatch(
                static_cast<UINT>((wrows[i] + kGemmRowsPerGroup - 1u) / kGemmRowsPerGroup), 1, 1);
        }
    }

    // The normed rows are consumed: hand the buffer back for the next layer's norm.
    transition(s, s.attn_norm_dev.Get(), D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
               D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
    if (s.trace) {
        s.list->EndQuery(s.ts_heap.Get(), D3D12_QUERY_TYPE_TIMESTAMP, ts::kStageNormQkv);
    }


    // 2. qk RMS-norm in place on both projectors. rows = tokens * heads: the layout is
    // [token][head][dim] and each head is normalised on its own, so the row index
    // spans both axes. A model without qk norm passes null weights and skips this.
    if (use_qk) {
        uav_barrier(s, s.ybuf.Get());
        struct QkNormSlot {
            std::uint32_t count;
            std::uint32_t rows;
            float epsilon;
            std::uint32_t pad;
        };
        auto* qp = reinterpret_cast<QkNormSlot*>(pbase + kQkQ);
        qp->count = static_cast<std::uint32_t>(head_dim);
        qp->rows = static_cast<std::uint32_t>(tokens * heads);
        qp->epsilon = epsilon;
        qp->pad = 0;
        auto* kp = reinterpret_cast<QkNormSlot*>(pbase + kQkK);
        kp->count = static_cast<std::uint32_t>(head_dim);
        kp->rows = static_cast<std::uint32_t>(tokens * kv_heads);
        kp->epsilon = epsilon;
        kp->pad = 0;

        // u0 and u1 are the same UAV range here (slots 5 and 6): the kernel reads and
        // writes element i only from the thread that owns it, so aliasing is benign,
        // and two UAV roots are the only legal way to alias one resource in D3D12.
        s.list->SetPipelineState(s.pso_qknorm.Get());
        s.list->SetComputeRootConstantBufferView(0, pb + kQkQ);
        s.list->SetComputeRootShaderResourceView(1, tab_va);
        s.list->SetComputeRootUnorderedAccessView(6, yv + out_off[0]);
        s.list->SetComputeRootUnorderedAccessView(5, yv + out_off[0]);
        s.list->Dispatch(static_cast<UINT>(tokens * heads), 1, 1);

        s.list->SetComputeRootConstantBufferView(0, pb + kQkK);
        s.list->SetComputeRootShaderResourceView(1, tab_va + wrow);
        s.list->SetComputeRootUnorderedAccessView(6, yv + out_off[1]);
        s.list->SetComputeRootUnorderedAccessView(5, yv + out_off[1]);
        s.list->Dispatch(static_cast<UINT>(tokens * kv_heads), 1, 1);
        uav_barrier(s, s.ybuf.Get());
    }

    if (s.trace) {
        s.list->EndQuery(s.ts_heap.Get(), D3D12_QUERY_TYPE_TIMESTAMP, ts::kStageQkNorm);
    }

    // 3. RoPE. Source is the GEMM output (SRV), destination the rotated staging buffer
    // (UAV): they cannot alias, hence the second buffer.
    transition(s, s.ybuf.Get(), D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
               D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
    auto* rq = reinterpret_cast<RopePrefillParams*>(pbase + kRopeQ);
    rq->heads = static_cast<std::uint32_t>(heads);
    rq->head_dim = static_cast<std::uint32_t>(head_dim);
    rq->pairs = static_cast<std::uint32_t>(pairs);
    rq->pad0 = interleaved ? 1u : 0u;
    rq->tokens = static_cast<std::uint32_t>(tokens);
    rq->pad1 = rq->pad2 = rq->pad3 = 0;
    auto* rk = reinterpret_cast<RopePrefillParams*>(pbase + kRopeK);
    *rk = *rq;
    rk->heads = static_cast<std::uint32_t>(kv_heads);

    s.list->SetPipelineState(s.pso_rope_prefill.Get());
    s.list->SetComputeRootConstantBufferView(0, pb + kRopeQ);
    s.list->SetComputeRootShaderResourceView(1, yv + out_off[0]);
    s.list->SetComputeRootShaderResourceView(2, tab_va + cos_off);
    s.list->SetComputeRootShaderResourceView(3, tab_va + sin_off);
    s.list->SetComputeRootUnorderedAccessView(5, av);
    s.list->Dispatch(static_cast<UINT>((tokens * q_width + 255u) / 256u), 1, 1);

    s.list->SetComputeRootConstantBufferView(0, pb + kRopeK);
    s.list->SetComputeRootShaderResourceView(1, yv + out_off[1]);
    s.list->SetComputeRootShaderResourceView(2, tab_va + cos_off);
    s.list->SetComputeRootShaderResourceView(3, tab_va + sin_off);
    s.list->SetComputeRootUnorderedAccessView(5, av + q_span);
    s.list->Dispatch(static_cast<UINT>((tokens * kv_width + 255u) / 256u), 1, 1);

    if (s.trace) {
        s.list->EndQuery(s.ts_heap.Get(), D3D12_QUERY_TYPE_TIMESTAMP, ts::kStageRope);
    }

    // 4. KV cache append straight from device memory. Both rows come from the staging
    // buffer now: rope wrote the rotated k into it and the v GEMM wrote v there, so the
    // append needs no host staging copy at all.
    const std::size_t kv_bytes = tokens * kv_width * sizeof(float);
    const std::size_t layer_stride =
        s.kv_heads * s.kv_context * s.kv_head_dim * sizeof(float);
    const std::size_t kv_dst = layer * layer_stride + start_pos * kv_width * sizeof(float);
    // One barrier covers every preceding UAV write to this buffer (the v GEMM and both
    // rope dispatches) before the copy engine reads it.
    uav_barrier(s, s.front_dev.Get());
    transition(s, s.front_dev.Get(), D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
               D3D12_RESOURCE_STATE_COPY_SOURCE);
    transition(s, s.kcache.Get(), D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
               D3D12_RESOURCE_STATE_COPY_DEST);
    transition(s, s.vcache.Get(), D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
               D3D12_RESOURCE_STATE_COPY_DEST);
    s.list->CopyBufferRegion(s.kcache.Get(), kv_dst, s.front_dev.Get(), q_span, kv_bytes);
    s.list->CopyBufferRegion(s.vcache.Get(), kv_dst, s.front_dev.Get(), out_off[2],
                             kv_bytes);
    transition(s, s.kcache.Get(), D3D12_RESOURCE_STATE_COPY_DEST,
               D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
    transition(s, s.vcache.Get(), D3D12_RESOURCE_STATE_COPY_DEST,
               D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
    if (s.trace) {
        s.list->EndQuery(s.ts_heap.Get(), D3D12_QUERY_TYPE_TIMESTAMP, ts::kStageKvAppend);
    }

    // 5. Flash attention in the SAME submission: Q is the buffer rope just filled and
    // K/V are the cache rows appended a moment ago, so the kernel runs on data that is
    // already in place. This is the second fence this stage used to pay for, and it is
    // now free: one submission covers QKV -> norm -> rope -> append -> attention, and
    // nothing at all comes back to the host.
    // ZEN_D3D12_ATTN_FRONT_FLASH=0 records the same work without the attention
    // dispatch, so this one binary can A/B the merge itself: the caller then runs the
    // standalone flash entry, which finds Q in this buffer (device Q) and leaves its own
    // output on the device too.
    static const bool front_flash_off = [] {
        const char* e = std::getenv("ZEN_D3D12_ATTN_FRONT_FLASH");
        return e && e[0] == '0';
    }();
    if (!front_flash_off) {
        transition(s, s.front_dev.Get(), D3D12_RESOURCE_STATE_COPY_SOURCE,
                   D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
        transition(s, s.kcache.Get(), D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                   D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
        transition(s, s.vcache.Get(), D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                   D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
        transition(s, s.fa_out.Get(), D3D12_RESOURCE_STATE_COPY_SOURCE,
                   D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
        flash_record_locked(s, av, s.fa_out->GetGPUVirtualAddress(), tokens, heads,
                            kv_heads, head_dim, inv_scale, layer, start_pos,
                            batch ? kFlashBatchSlotBase + (s.batch_used_layers % slabs) * 256
                                  : 0);
        // Hand the caches back in the state decode and the next front submission assume,
        // and leave the attention output in UNORDERED_ACCESS: the FFN chain reads it.
        transition(s, s.kcache.Get(), D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
                   D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
        transition(s, s.vcache.Get(), D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
                   D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
        transition(s, s.front_dev.Get(), D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
                   D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
    } else {
        // Unrotated Q stays put for the standalone flash entry to read.
        transition(s, s.front_dev.Get(), D3D12_RESOURCE_STATE_COPY_SOURCE,
                   D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
    }
    transition(s, s.ybuf.Get(), D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
               D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
    if (s.trace) {
        s.list->EndQuery(s.ts_heap.Get(), D3D12_QUERY_TYPE_TIMESTAMP, ts::kStageFlash);
    }

    if (ffn) {
        // FFN half in this same list: its attn_output GEMM reads the attention output
        // flash just wrote into fa_out, so the layer pays ONE fence from the residual
        // base to the new residual base instead of two.
        ffn_prefill_record_locked(s, fplan);
    }
    if (s.batch_open) {
        // Stay open for the next layer: no Close, no submit, no fence. The residual stays
        // in ybuf exactly as the single-layer path leaves it when keep_resident is set, so
        // the next layer's res_in test and the final flush both behave unchanged.
        s.prefill_resident = true;
        s.prefill_res_off = fplan.a_fin;
        s.prefill_res_tokens = tokens;
        s.prefill_res_hidden = hidden;
        s.prefill_out_host = ffn->out;
        s.prefill_host_valid = false;
        s.batch_next_layer = layer + 1;
        ++s.batch_used_layers;
        s.stats.dispatches += 16;
        ++s.stats.batches;
        return true;
    }
    if (s.trace) {
        s.list->EndQuery(s.ts_heap.Get(), D3D12_QUERY_TYPE_TIMESTAMP, 1);
        s.list->ResolveQueryData(s.ts_heap.Get(), D3D12_QUERY_TYPE_TIMESTAMP, 0,
                                 ts::kTableResolveCount, s.ts_read.Get(), 0);
    }
    s.list->Close();
    s.last_record_us = static_cast<std::uint64_t>(
        std::chrono::duration_cast<std::chrono::microseconds>(
            std::chrono::steady_clock::now() - record_start)
            .count());
    // CPU-side cost of one whole prefill layer: submission plus the fence that waits
    // for it. Compared with the stamped GPU interval below, this is the only way to
    // tell a slow kernel from a slow submission path. The per-layer line printed below
    // splits that host time into record, submit and wait; this scope keeps the total.
    {
        zen::diag::Scope cpu("prefill.layer.submit", zen::diag::Phase::compute);
        if (!execute_and_wait(s)) return false;
    }
    // Per-layer host split, printed once the stage table below has resolved this layer's
    // stamped GPU total: with gpu on the same line, wait-gpu is the time the fence covers
    // that no kernel stamp does, measured per layer instead of inferred from a pass mean.
    std::uint64_t layer_gpu_us = 0;

    // Split the layer bracket into its stages. A layer with an unstamped or out-of-order
    // boundary is skipped whole instead of being reported as a bogus delta.
    if (s.trace && s.ts_read) {
        std::uint64_t* st = nullptr;
        const D3D12_RANGE range{0, ts::kTableResolveCount * sizeof(std::uint64_t)};
        if (SUCCEEDED(s.ts_read->Map(0, &range, reinterpret_cast<void**>(&st)))) {
            static const int kSlot[11] = {ts::kTableStart,    ts::kStageNormQkv,
                                         ts::kStageQkNorm,   ts::kStageRope,
                                         ts::kStageKvAppend, ts::kStageFlash,
                                         ts::kStageFfnPre,   ts::kStageSilu,
                                         ts::kStageDown,     ts::kStageAddn,
                                         ts::kStageFfnAddnEnd};
            std::uint64_t b[11];
            for (int i = 0; i < 11; ++i) b[i] = st[kSlot[i]];
            // A pass starts at its layer 0, so that is where the table restarts: one
            // prefill invocation, one token count, one layer count.
            if (layer == 0) {
                for (int i = 0; i < 10; ++i) s.stage_us[i] = 0;
                s.stage_layers = 0;
                s.stage_bracket_us = 0;
                s.stage_host_us = 0;
                s.stage_tokens = 0;
            }
            bool ordered = true;
            for (int i = 0; i < 11; ++i) ordered = ordered && b[i] != 0;
            for (int i = 0; ordered && i < 10; ++i) ordered = b[i + 1] > b[i];
            if (ordered) {
                std::uint64_t layer_us = 0;
                for (int i = 0; i < 10; ++i) {
                    const std::uint64_t stage_us = static_cast<std::uint64_t>(
                        static_cast<double>(b[i + 1] - b[i]) * 1000000.0 /
                        static_cast<double>(s.ts_freq));
                    s.stage_us[i] += stage_us;
                    layer_us += stage_us;
                }
                // The stage deltas tile exactly the interval the layer's submission
                // covered, so this counts each GPU microsecond once -- which gpu_us
                // cannot promise, since more than one bracket feeds it.
                s.stats.stamped_us += layer_us;
                layer_gpu_us = layer_us;
                ++s.stage_layers;
                s.stage_tokens = static_cast<std::uint32_t>(tokens);
                s.stage_host_us += s.last_record_us + s.last_submit_us + s.last_wait_us;
                if (st[1] > st[0]) {
                    s.stage_bracket_us += static_cast<std::uint64_t>(
                        static_cast<double>(st[1] - st[0]) * 1000000.0 /
                        static_cast<double>(s.ts_freq));
                }
            }
            const D3D12_RANGE none{0, 0};
            s.ts_read->Unmap(0, &none);
        }
    }

    // How much contiguous device Q the flash path may read out of this buffer.

    s.front_bytes = static_cast<std::size_t>(total);
    if (s.trace) {
        std::uint64_t* stamps = nullptr;
        const D3D12_RANGE stamp_range{0, 2 * sizeof(std::uint64_t)};
        if (SUCCEEDED(s.ts_read->Map(0, &stamp_range, reinterpret_cast<void**>(&stamps)))) {
            if (stamps[1] > stamps[0]) {
                s.stats.gpu_us += static_cast<std::uint64_t>(
                    static_cast<double>(stamps[1] - stamps[0]) * 1000000.0 /
                    static_cast<double>(s.ts_freq));
            }
            const D3D12_RANGE none{0, 0};
            s.ts_read->Unmap(0, &none);
        }
    }
    if (s.trace) {
        const std::uint64_t host_us = s.last_record_us + s.last_submit_us + s.last_wait_us;
        const double pct = host_us ? 100.0 / static_cast<double>(host_us) : 0.0;
        // No stamped total means the table was skipped for this layer (unstamped or
        // out-of-order boundary); the wait is then unattributable and says so instead of
        // reporting the whole fence as gap.
        char gap_txt[24] = "n/a";
        if (layer_gpu_us) {
            std::snprintf(gap_txt, sizeof gap_txt, "%lld",
                          static_cast<long long>(s.last_wait_us) -
                              static_cast<long long>(layer_gpu_us));
        }
        std::printf("[d3d12] prefill layer[%zu]%s record=%llu submit=%llu wait=%llu gpu=%llu"
                    " gap=%s us  (record %.1f%% submit %.1f%% wait %.1f%% of %.2f ms host)\n",
                    layer, batch ? " carried" : "",
                    static_cast<unsigned long long>(s.last_record_us),
                    static_cast<unsigned long long>(s.last_submit_us),
                    static_cast<unsigned long long>(s.last_wait_us),
                    static_cast<unsigned long long>(layer_gpu_us), gap_txt,
                    static_cast<double>(s.last_record_us) * pct,
                    static_cast<double>(s.last_submit_us) * pct,
                    static_cast<double>(s.last_wait_us) * pct,
                    static_cast<double>(host_us) / 1000.0);
    }
    if (ffn) {
        // The rows stay in ybuf: the next layer's attention norm and its residual add both
        // read them there, which is what removes the per-layer host round trip.
        s.prefill_resident = true;
        s.prefill_res_off = fplan.a_fin;
        s.prefill_res_tokens = tokens;
        s.prefill_res_hidden = hidden;
        s.prefill_out_host = ffn->out;
        if (ffn->keep_resident) {
            s.prefill_host_valid = false;
        } else {
            zen::diag::Scope srb("prefill.ffn_readback", zen::diag::Phase::compute);
            void* mapped = nullptr;
            const D3D12_RANGE read_range{0, fplan.x_bytes};
            if (FAILED(s.yread->Map(0, &read_range, &mapped))) return false;
            s.prefill_x_finite = copy_check_finite(static_cast<const float*>(mapped), ffn->out,
                                                   fplan.x_bytes);
            const D3D12_RANGE written{0, 0};
            s.yread->Unmap(0, &written);
            s.prefill_host_valid = true;
        }
    } else {
        // Attention-only: the caller finishes the layer on the host, so the device copy no
        // longer holds this layer's output.
        s.prefill_resident = false;
        s.prefill_host_valid = true;
    }
    // The device cache now holds these positions. The resident record the runtime's
    // cache-hit fast path consults is left alone on purpose: its helper sits inside the
    // anonymous namespace further down, and under-reporting residency only makes the
    // caller append again (correct), while over-reporting would let it skip a write.
    s.stats.dispatches += ffn ? 16 : 8;
    ++s.stats.batches;
    return true;
}

bool attn_prefill_front(const float* x, const float* norm_weight, std::size_t hidden,
                        const std::uint8_t* q_w,
                        const std::uint8_t* k_w, const std::uint8_t* v_w,
                        std::size_t q_width, std::size_t kv_width, const float* q_norm,
                        const float* k_norm, std::size_t tokens, std::size_t heads,
                        std::size_t kv_heads,
                        std::size_t head_dim, std::size_t pairs, bool interleaved,
                        const float* cos, const float* sin, std::size_t layer,
                        std::size_t start_pos, float epsilon, float inv_scale,
                        const PrefillFfn* ffn) noexcept {
    State& s = state();
    std::lock_guard<std::mutex> lock(s.mutex);
    if (!init_locked(s)) return false;
    // Diagnostic: decline one layer on purpose so the host fallback, the device-residual
    // flush and the invalidation it needs can be exercised end to end.
    // ZEN_D3D12_FRONT_DECLINE_LAYER=<layer index>.
    {
        static const long decline_layer = [] {
            const char* e = std::getenv("ZEN_D3D12_FRONT_DECLINE_LAYER");
            return e ? std::strtol(e, nullptr, 10) : -1L;
        }();
        if (decline_layer >= 0 && static_cast<long>(layer) == decline_layer) {
            prefill_residual_flush_locked(s);
            ++s.stats.fallbacks;
            return false;
        }
    }
    if (!attn_prefill_front_locked(s, x, norm_weight, hidden, q_w, k_w, v_w, q_width,
                                   kv_width,
                                   q_norm, k_norm, tokens, heads, kv_heads, head_dim,
                                   pairs, interleaved, cos, sin,
                                   layer, start_pos, epsilon, inv_scale, ffn)) {
        // Whatever declined, the caller resumes from its own rows: make them current.
        prefill_residual_flush_locked(s);
        ++s.stats.fallbacks;
        return false;
    }
    // This front writes the layer's prompt keys and values into the device cache from
    // VRAM, and on that path the runtime skips its own host copies and its own append
    // call. Claim the positions here, or the residency record starts at the first
    // decode position: a reused prompt then looks absent from the cache and the caller
    // re-appends it from a host buffer this path never filled.
    kv_resident_merge(s, layer, start_pos, tokens);
    return true;
}

// Matches attention.hlsl's cbuffer exactly: 8 uints then floats, then the two
// layer-slice element offsets the UAV reads are relative to - 14 dwords in total.
struct AttnParams {
    std::uint32_t heads;
    std::uint32_t kv_heads;
    std::uint32_t head_dim;
    std::uint32_t context;
    std::uint32_t first_pos;
    std::uint32_t pos;
    std::uint32_t scores_off;
    std::uint32_t out_off;
    float inv_scale;
    float pad0, pad1, pad2;
    std::uint32_t kv_base;
    std::uint32_t v_base;
};

namespace {
constexpr std::uint64_t kAttnParamOffset = 1280;
}

// (Re)creates a CPU-visible buffer and maps it. Upload-heap resources are used for
// q/k/v and the cos/sin table because those are only ever read as SRVs on the GPU, and
// staying CPU-visible avoids a staging copy for a few kilobytes per layer.
bool attn_upload(State& s, ComPtr<ID3D12Resource>& buf, void*& cpu, std::size_t& cap,
                 std::size_t bytes) {
    if (bytes <= cap && buf) {
        return true;
    }
    buf.Reset();
    cpu = nullptr;
    cap = 0;
    buf = create_buffer(s.device.Get(), bytes, upload_heap_type(), upload_heap_state());
    if (!buf || FAILED(buf->Map(0, nullptr, &cpu))) {
        buf.Reset();
        cpu = nullptr;
        return false;
    }
    cap = bytes;
    return true;
}

// Creates a VRAM buffer whose state the caller manages explicitly. COMMON as the
// initial state keeps the first barrier honest whatever heap the caller picked.
bool attn_device(State& s, ComPtr<ID3D12Resource>& buf, std::size_t& cap, std::size_t bytes) {
    if (bytes <= cap && buf) {
        return true;
    }
    buf.Reset();
    cap = 0;
    D3D12_HEAP_PROPERTIES heap{};
    heap.Type = D3D12_HEAP_TYPE_DEFAULT;
    D3D12_RESOURCE_DESC desc{};
    desc.Dimension = D3D12_RESOURCE_DIMENSION_BUFFER;
    desc.Width = bytes;
    desc.Height = 1;
    desc.DepthOrArraySize = 1;
    desc.MipLevels = 1;
    desc.SampleDesc.Count = 1;
    desc.Layout = D3D12_TEXTURE_LAYOUT_ROW_MAJOR;
    // Without this flag every use as a UAV is an invalid call that removes the device,
    // which is what made the first attention_block submission poison every allocation
    // after it. reserve_scratch sets it for ybuf for exactly this reason.
    desc.Flags = D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS;
    if (FAILED(s.device->CreateCommittedResource(&heap, D3D12_HEAP_FLAG_NONE, &desc,
                                                 D3D12_RESOURCE_STATE_COMMON, nullptr,
                                                 IID_PPV_ARGS(&buf)))) {
        buf.Reset();
        return false;
    }
    cap = bytes;
    return true;
}

// Packing for State::kv_shape. 21 bits per field is far above any real shape
// (layers < 200, kv_heads <= 8 * 64, head_dim <= 256); the static_asserts keep a
// future caller from silently truncating into another shape's key.
static constexpr std::uint64_t kv_shape_word(std::size_t layers, std::size_t kv_heads,
                                            std::size_t head_dim) noexcept {
    return (std::uint64_t(layers) << 42) | (std::uint64_t(kv_heads) << 21) |
           std::uint64_t(head_dim);
}
static_assert(kv_shape_word((std::size_t(1) << 21) - 1, (std::size_t(1) << 21) - 1,
                            (std::size_t(1) << 21) - 1) == ((std::uint64_t(1) << 63) - 1),
              "kv_shape packing would collide");

bool kv_cache_ready(std::size_t layers, std::size_t kv_heads, std::size_t head_dim) noexcept {
    // Deliberately does not take State::mutex: this runs once per layer per token, and
    // the mutex is held across GPU submissions. acquire pairs with the release store in
    // kv_cache_configure, so a true answer also means the buffers it names are published.
    return state().kv_shape.load(std::memory_order_acquire) ==
           kv_shape_word(layers, kv_heads, head_dim);
}

bool kv_cache_configure(std::size_t layers, std::size_t context, std::size_t kv_heads,
                        std::size_t head_dim) noexcept {
    const char* trace_env = std::getenv("ZEN_D3D12_TRACE");
    bool trace = trace_env && trace_env[0] == '1';
    if (trace) std::printf("[d3d12] kv_cache_configure: layers=%zu context=%zu kv_heads=%zu head_dim=%zu\n", layers, context, kv_heads, head_dim);

    if (!layers || !context || !kv_heads || !head_dim) {
        if (trace) std::printf("[d3d12] kv_cache_configure: FAIL - zero params\n");
        return false;
    }
    State& s = state();
    std::lock_guard<std::mutex> lock(s.mutex);
    if (!init_locked(s)) {
        if (trace) std::printf("[d3d12] kv_cache_configure: FAIL - init_locked\n");
        return false;
    }
    // Republish even on the already-configured path: it costs one store, and it keeps
    // the word correct for a caller that rebuilt State (shutdown) or races a reset.
    s.kv_shape.store(kv_shape_word(layers, kv_heads, head_dim), std::memory_order_release);
    if (s.kcache && s.kv_layers == layers && s.kv_context == context &&
        s.kv_heads == kv_heads && s.kv_head_dim == head_dim) {
        if (trace) std::printf("[d3d12] kv_cache_configure: already configured, returning true\n");
        return true;
    }
    const std::size_t bytes = layers * kv_heads * context * head_dim * sizeof(float);
    if (trace) std::printf("[d3d12] kv_cache_configure: allocating %zu bytes\n", bytes);
    // The buffers are about to be replaced: stop advertising the old shape first, so a
    // concurrent kv_cache_ready cannot pair a live word with half-freed resources. The
    // success store below republishes only after both allocations succeed.
    s.kv_shape.store(0, std::memory_order_release);
    s.kcache.Reset();
    s.vcache.Reset();
    D3D12_HEAP_PROPERTIES heap{};
    heap.Type = D3D12_HEAP_TYPE_DEFAULT;
    D3D12_RESOURCE_DESC desc{};
    desc.Dimension = D3D12_RESOURCE_DIMENSION_BUFFER;
    desc.Width = bytes;
    desc.Height = 1;
    desc.DepthOrArraySize = 1;
    desc.MipLevels = 1;
    desc.SampleDesc.Count = 1;
    desc.Layout = D3D12_TEXTURE_LAYOUT_ROW_MAJOR;
    // The caches are written by compute (rope-k / v matvec UAV stores when
    // ZEN_D3D12_KVDIRECT is on) and read back by the attention kernel as UAVs, so both
    // buffers carry the UAV flag and are created directly in UNORDERED_ACCESS. They
    // stay in that state for their whole life: no per-layer transition ever runs on
    // these 256MB buffers, only COPY_DEST cycles around the prefill appends and a
    // NSR cycle inside the flash-attention prefill submission.
    desc.Flags = D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS;
    if (FAILED(s.device->CreateCommittedResource(&heap, D3D12_HEAP_FLAG_NONE, &desc,
                                                 D3D12_RESOURCE_STATE_UNORDERED_ACCESS, nullptr,
                                                 IID_PPV_ARGS(&s.kcache)))) {
        std::fprintf(stderr, "kv: kcache create %zu bytes failed\n", bytes);
        if (trace) std::printf("[d3d12] kv_cache_configure: FAIL - kcache create\n");
        return false;
    }
    if (FAILED(s.device->CreateCommittedResource(&heap, D3D12_HEAP_FLAG_NONE, &desc,
                                                 D3D12_RESOURCE_STATE_UNORDERED_ACCESS, nullptr,
                                                 IID_PPV_ARGS(&s.vcache)))) {
        std::fprintf(stderr, "kv: vcache create %zu bytes failed\n", bytes);
        s.kcache.Reset();
        if (trace) std::printf("[d3d12] kv_cache_configure: FAIL - vcache create\n");
        return false;
    }
    s.kv_layers = layers;
    s.kv_context = context;
    s.kv_heads = kv_heads;
    s.kv_head_dim = head_dim;
    s.kv_shape.store(kv_shape_word(layers, kv_heads, head_dim), std::memory_order_release);
    // Fresh buffers hold nothing: no position can be claimed resident. (The
    // same-shape early return above deliberately KEEPS the existing record - the
    // runtime re-checks the cache on every decode step through
    // device_attention_available, and invalidating there would make the resident
    // skip unreachable.)
    s.kv_resident.assign(layers, {});
    if (trace) std::printf("[d3d12] kv_cache_configure: SUCCESS\n");
    return true;
}

void kv_cache_reset() noexcept {
    State& s = state();
    std::lock_guard<std::mutex> lock(s.mutex);
    // Cleared unconditionally: a failed configure can leave the shape fields naming a
    // buffer that no longer exists, so this must not sit behind the kcache check.
    s.kv_shape.store(0, std::memory_order_release);
    if (!s.kcache) {
        return;
    }
    s.kcache.Reset();
    s.vcache.Reset();
    s.kv_layers = s.kv_context = s.kv_heads = s.kv_head_dim = 0;
    // The buffers are gone; nothing is resident any more.
    s.kv_resident.clear();
}

bool kv_cache_prefix_resident(std::size_t first_pos, std::size_t count) noexcept {
    State& s = state();
    std::lock_guard<std::mutex> lock(s.mutex);
    if (!s.ready || s.failed || !s.kcache || s.kv_layers == 0) {
        return false;
    }
    if (s.kv_resident.size() != s.kv_layers) {
        return false;
    }
    for (std::size_t layer = 0; layer < s.kv_layers; ++layer) {
        if (!kv_resident_covers(s, layer, first_pos, count)) {
            return false;
        }
    }
    return true;
}

bool kv_cache_truncate(std::size_t length) noexcept {
    State& s = state();
    std::lock_guard<std::mutex> lock(s.mutex);
    if (!s.ready || s.failed || !s.kcache || s.kv_layers == 0) {
        return false;
    }
    if (s.kv_resident.size() != s.kv_layers) {
        return false;
    }
    for (std::size_t layer = 0; layer < s.kv_layers; ++layer) {
        State::KvResidentSpan& span = s.kv_resident[layer];
        if (!span.valid || length <= span.first) {
            span = {};
            continue;
        }
        if (length - span.first < span.count) {
            span.count = length - span.first;
        }
    }
    return true;
}

// Whole attention block of one decode step on the device:
//   qr = rope(q);  kr = rope(k);  cache[..][pos] = kr / v;
//   att = softmax(qr . cache_k / sqrt(d)) . cache_v
// One submission, one readback of `att`. The cache never leaves VRAM, which is the
// point of tasks 4 and 6 in docs/d3d12_full_backend_todo.md.
bool attn_block_locked(State& s, const float* q, const float* k, const float* v,
                       const float* cos, const float* sin, std::size_t heads,
                       std::size_t kv_heads, std::size_t head_dim, std::size_t pairs,
                       std::size_t layer, std::size_t pos, std::size_t first_pos,
                       float* out, bool interleaved_pairs) {
    if (!heads || !kv_heads || !head_dim || !pairs || pairs * 2 > head_dim) {
        return false;
    }
    if (!s.kcache || layer >= s.kv_layers || pos >= s.kv_context) {
        return false;
    }
    if (s.kv_heads != kv_heads || s.kv_head_dim != head_dim) {
        return false;
    }

    const bool kv_direct = kv_direct_enabled();
    const std::size_t stride = s.kv_heads * s.kv_context * s.kv_head_dim * sizeof(float);
    const std::size_t dst = layer * stride + pos * kv_heads * head_dim * sizeof(float);
    // Direct k append: rope-k writes its output straight into the cache row through the
    // u0 UAV binding. Root UAV addresses must be 256B aligned, so a row that lands on an
    // odd offset (never true for real models) keeps the copy path.
    const bool k_direct = kv_direct && (dst % 256 == 0);

    const std::size_t q_bytes = heads * head_dim * sizeof(float);
    const std::size_t kv_bytes = kv_heads * head_dim * sizeof(float);
    const std::size_t tab_bytes = pairs * sizeof(float);
    // Scores and the block output are disjoint regions of one UAV, because the root
    // signature exposes a single UAV slot. See attention.hlsl.
    const std::size_t scores_floats = heads * s.kv_context;
    const std::size_t att_floats = heads * head_dim;
    const std::size_t datt_bytes = (scores_floats + att_floats) * sizeof(float);

    if (!attn_upload(s, s.dq, s.dq_cpu, s.dq_cap, q_bytes)) {
        std::fprintf(stderr, "attn: dq upload %zu bytes failed\n", q_bytes);
        return false;
    }
    if (!attn_upload(s, s.dk, s.dk_cpu, s.dk_cap, kv_bytes)) {
        std::fprintf(stderr, "attn: dk upload %zu bytes failed\n", kv_bytes);
        return false;
    }
    if (!attn_upload(s, s.dv, s.dv_cpu, s.dv_cap, kv_bytes)) {
        std::fprintf(stderr, "attn: dv upload %zu bytes failed\n", kv_bytes);
        return false;
    }
    if (!attn_upload(s, s.dcos, s.dcos_cpu, s.dcos_cap, tab_bytes)) {
        std::fprintf(stderr, "attn: dcos upload %zu bytes failed\n", tab_bytes);
        return false;
    }
    if (!attn_upload(s, s.dsin, s.dsin_cpu, s.dsin_cap, tab_bytes)) {
        std::fprintf(stderr, "attn: dsin upload %zu bytes failed\n", tab_bytes);
        return false;
    }
    if (!attn_device(s, s.dqr, s.dqr_cap, q_bytes)) {
        std::fprintf(stderr, "attn: dqr device %zu bytes failed\n", q_bytes);
        return false;
    }
    // dkr is only a staging stop for the copy path; with the direct append rope-k never
    // writes it, so the buffer is not even created.
    if (!k_direct && !attn_device(s, s.dkr, s.dkr_cap, kv_bytes)) {
        std::fprintf(stderr, "attn: dkr device %zu bytes failed\n", kv_bytes);
        return false;
    }
    if (!attn_device(s, s.datt, s.datt_cap, datt_bytes)) {
        std::fprintf(stderr, "attn: datt device %zu bytes failed\n", datt_bytes);
        return false;
    }
    if (!reserve_scratch(s, q_bytes, q_bytes)) {
        std::fprintf(stderr, "attn: reserve_scratch %zu bytes failed\n", q_bytes);
        return false;
    }

    std::memcpy(s.dq_cpu, q, q_bytes);
    std::memcpy(s.dk_cpu, k, kv_bytes);
    std::memcpy(s.dv_cpu, v, kv_bytes);
    std::memcpy(s.dcos_cpu, cos, tab_bytes);
    std::memcpy(s.dsin_cpu, sin, tab_bytes);

    auto* rp = reinterpret_cast<RopeParams*>(static_cast<std::uint8_t*>(s.params_cpu) +
                                             kRopeParamOffset);
    auto* ap = reinterpret_cast<AttnParams*>(static_cast<std::uint8_t*>(s.params_cpu) +
                                             kAttnParamOffset);

    s.allocator->Reset();
    s.list->Reset(s.allocator.Get(), s.pso_rope.Get());
    s.list->SetComputeRootSignature(s.root.Get());
    s.current_comp = Comp::Norms;

    // 1/2. RoPE on q and k. q lands in VRAM scratch; k lands either straight in the
    // cache row (direct) or in dkr for the copy below.
    transition(s, s.dqr.Get(), D3D12_RESOURCE_STATE_COMMON,
               D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
    if (!k_direct) {
        transition(s, s.dkr.Get(), D3D12_RESOURCE_STATE_COMMON,
                   D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
    }

    const UINT rope_groups = static_cast<UINT>((heads * head_dim + 255) / 256);
    rp->heads = static_cast<std::uint32_t>(heads);
    rp->head_dim = static_cast<std::uint32_t>(head_dim);
    rp->pairs = static_cast<std::uint32_t>(pairs);
    rp->pad0 = interleaved_pairs ? 1u : 0u;
    s.list->SetComputeRootConstantBufferView(0, s.params->GetGPUVirtualAddress() +
                                                    kRopeParamOffset);
    s.list->SetComputeRootShaderResourceView(1, s.dq->GetGPUVirtualAddress());
    s.list->SetComputeRootShaderResourceView(2, s.dcos->GetGPUVirtualAddress());
    s.list->SetComputeRootShaderResourceView(3, s.dsin->GetGPUVirtualAddress());
    s.list->SetComputeRootUnorderedAccessView(5, s.dqr->GetGPUVirtualAddress());
    s.list->Dispatch(rope_groups, 1, 1);

    // Separate parameter slot: both rope dispatches used to share one cbuffer, and the
    // GPU reads the slot at execution time, so the q dispatch would have run with the
    // k dispatch's head count.
    const UINT krope_groups = static_cast<UINT>((kv_heads * head_dim + 255) / 256);
    auto* krp = reinterpret_cast<RopeParams*>(static_cast<std::uint8_t*>(s.params_cpu) +
                                              kRopeParamOffset2);
    krp->heads = static_cast<std::uint32_t>(kv_heads);
    krp->head_dim = static_cast<std::uint32_t>(head_dim);
    krp->pairs = static_cast<std::uint32_t>(pairs);
    krp->pad0 = interleaved_pairs ? 1u : 0u;
    s.list->SetComputeRootConstantBufferView(0, s.params->GetGPUVirtualAddress() +
                                                    kRopeParamOffset2);
    s.list->SetComputeRootShaderResourceView(1, s.dk->GetGPUVirtualAddress());
    s.list->SetComputeRootUnorderedAccessView(
        5, k_direct ? (s.kcache->GetGPUVirtualAddress() + dst) : s.dkr->GetGPUVirtualAddress());
    s.list->Dispatch(krope_groups, 1, 1);

    // 3. Append k and v at this position. Direct mode: k is already in the cache (the
    // rope store above) and only the UAV barrier below orders it; v still comes from
    // the host, so its row is the one copy left in this path. Copy mode: both rows are
    // device-to-device CopyBufferRegions, cycling the caches through COPY_DEST from
    // their permanent UNORDERED_ACCESS state.
    transition(s, s.dqr.Get(), D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
               D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
    if (!k_direct) {
        transition(s, s.dkr.Get(), D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                   D3D12_RESOURCE_STATE_COPY_SOURCE);
    }
    transition(s, s.vcache.Get(), D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
               D3D12_RESOURCE_STATE_COPY_DEST);
    if (!k_direct) {
        transition(s, s.kcache.Get(), D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                   D3D12_RESOURCE_STATE_COPY_DEST);
        s.list->CopyBufferRegion(s.kcache.Get(), dst, s.dkr.Get(), 0, kv_bytes);
        transition(s, s.kcache.Get(), D3D12_RESOURCE_STATE_COPY_DEST,
                   D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
    }
    s.list->CopyBufferRegion(s.vcache.Get(), dst, s.dv.Get(), 0, kv_bytes);
    transition(s, s.vcache.Get(), D3D12_RESOURCE_STATE_COPY_DEST,
               D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
    if (k_direct) {
        // Order rope-k's cache write (and the v copy) before attention reads them.
        uav_barrier(s, nullptr);
    }

    // 4. Attention over the whole visible window. The caches are read as UAVs (u1/u2,
    // whole buffers, always 256B-aligned); the layer slice offset rides in the cbuffer.
    transition(s, s.datt.Get(), D3D12_RESOURCE_STATE_COMMON,
               D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
    const bool a2 = use_attn2(s, pos);
    s.list->SetPipelineState(a2 ? s.pso_attn2.Get() : s.pso_attn.Get());
    ap->heads = static_cast<std::uint32_t>(heads);
    ap->kv_heads = static_cast<std::uint32_t>(kv_heads);
    ap->head_dim = static_cast<std::uint32_t>(head_dim);
    ap->context = static_cast<std::uint32_t>(s.kv_context);
    ap->first_pos = static_cast<std::uint32_t>(first_pos);
    ap->pos = static_cast<std::uint32_t>(pos);
    ap->scores_off = 0;
    ap->out_off = static_cast<std::uint32_t>(scores_floats);
    ap->inv_scale = 1.0f / std::sqrt(static_cast<float>(head_dim));
    ap->pad0 = ap->pad1 = ap->pad2 = 0.0f;
    const std::uint32_t kv_base =
        static_cast<std::uint32_t>(layer * kv_heads * s.kv_context * head_dim);
    ap->kv_base = kv_base;
    ap->v_base = kv_base;
    s.list->SetComputeRootConstantBufferView(0, s.params->GetGPUVirtualAddress() +
                                                    kAttnParamOffset);
    s.list->SetComputeRootShaderResourceView(1, s.dqr->GetGPUVirtualAddress());
    s.list->SetComputeRootUnorderedAccessView(6, s.kcache->GetGPUVirtualAddress());
    s.list->SetComputeRootUnorderedAccessView(7, s.vcache->GetGPUVirtualAddress());
    s.list->SetComputeRootUnorderedAccessView(5, s.datt->GetGPUVirtualAddress());
    s.current_comp = Comp::Projections;
    // attention.hlsl: one 32-thread group per head, grid = heads.
    // attention2 (a2): two heads per 64-thread group, grid = ceil(heads/2).
    s.list->Dispatch(a2 ? static_cast<UINT>((heads + 1) / 2) : static_cast<UINT>(heads), 1, 1);
    if (kv_direct) {
        // Order this layer's cache reads before the next call's cache writes (WAR).
        uav_barrier(s, nullptr);
    }

    // 5. Read back only the attention output region.
    transition(s, s.datt.Get(), D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
               D3D12_RESOURCE_STATE_COPY_SOURCE);
    s.list->CopyBufferRegion(s.yread.Get(), 0, s.datt.Get(), scores_floats * sizeof(float),
                             q_bytes);
    // Return every scratch buffer to COMMON so the next call can assume that state.
    // Leaving them in UAV/SRV made the second position transition from a stale state,
    // which is an invalid barrier and removes the device.
    transition(s, s.datt.Get(), D3D12_RESOURCE_STATE_COPY_SOURCE,
               D3D12_RESOURCE_STATE_COMMON);
    transition(s, s.dqr.Get(), D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
               D3D12_RESOURCE_STATE_COMMON);
    if (!k_direct) {
        transition(s, s.dkr.Get(), D3D12_RESOURCE_STATE_COPY_SOURCE,
                   D3D12_RESOURCE_STATE_COMMON);
    }
    s.list->Close();

    if (!execute_and_wait(s)) {
        std::fprintf(stderr, "attn: execute_and_wait failed (pos=%zu)\n", pos);
        return false;
    }

    void* mapped = nullptr;
    const D3D12_RANGE read_range{0, q_bytes};
    if (FAILED(s.yread->Map(0, &read_range, &mapped))) {
        std::fprintf(stderr, "attn: readback Map failed pos=%zu removed_reason=0x%08lx\n", pos,
                     static_cast<unsigned long>(s.device->GetDeviceRemovedReason()));
        return false;
    }
    std::memcpy(out, mapped, q_bytes);
    const D3D12_RANGE written{0, 0};
    s.yread->Unmap(0, &written);
    s.stats.dispatches += 3;
    kv_resident_merge(s, layer, pos, 1);
    return true;
}

// Appends one token's k and v to the device cache during prefill.
//
// Prefill computes its attention on the host, but decode reads the device cache, so the
// prompt positions have to land there too. Without this the device cache holds nothing
// but decoded positions and decode attends over a window starting at the prompt end.
// This is a pure copy - no dispatch - so it costs two CopyBufferRegion calls.
bool kv_cache_append_locked(State& s, std::size_t layer, std::size_t pos, const float* k,
                            const float* v, std::size_t kv_heads, std::size_t head_dim) {
    if (!s.kcache || layer >= s.kv_layers || pos >= s.kv_context) {
        return false;
    }
    if (s.kv_heads != kv_heads || s.kv_head_dim != head_dim) {
        return false;
    }
    const std::size_t kv_bytes = kv_heads * head_dim * sizeof(float);
    if (!reserve_scratch(s, kv_bytes * 2, kv_bytes * 2)) {
        return false;
    }
    std::memcpy(s.x_cpu, k, kv_bytes);
    std::memcpy(static_cast<std::uint8_t*>(s.x_cpu) + kv_bytes, v, kv_bytes);

    const std::size_t stride = s.kv_heads * s.kv_context * s.kv_head_dim * sizeof(float);
    const std::size_t dst = layer * stride + pos * kv_bytes;

    // Same-queue append. The KV cache is read by the attention dispatches on the
    // compute queue, so writing it from the separate copy queue would race a
    // resource that the compute queue still had bound as an SRV - the barrier
    // tracking here is per-queue, so that hazard is invisible to the runtime and
    // ends in a removed device. One queue, one ordering, no cross-queue sync.
    // The caches live in UNORDERED_ACCESS, so the COPY_DEST cycles run from there.
    s.allocator->Reset();
    s.list->Reset(s.allocator.Get(), nullptr);
    transition(s, s.kcache.Get(), D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
               D3D12_RESOURCE_STATE_COPY_DEST);
    transition(s, s.vcache.Get(), D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
               D3D12_RESOURCE_STATE_COPY_DEST);
    s.list->CopyBufferRegion(s.kcache.Get(), dst, s.xbuf.Get(), 0, kv_bytes);
    s.list->CopyBufferRegion(s.vcache.Get(), dst, s.xbuf.Get(), kv_bytes, kv_bytes);
    transition(s, s.kcache.Get(), D3D12_RESOURCE_STATE_COPY_DEST,
               D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
    transition(s, s.vcache.Get(), D3D12_RESOURCE_STATE_COPY_DEST,
               D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
    s.list->Close();

    if (!execute_and_wait(s)) {
        return false;
    }
    kv_resident_merge(s, layer, pos, 1);
    return true;
}

bool kv_cache_append(std::size_t layer, std::size_t pos, const float* k, const float* v,
                     std::size_t kv_heads, std::size_t head_dim) noexcept {
    State& s = state();
    std::lock_guard<std::mutex> lock(s.mutex);
    if (!init_locked(s)) {
        return false;
    }
    if (!kv_cache_append_locked(s, layer, pos, k, v, kv_heads, head_dim)) {
        ++s.stats.fallbacks;
        return false;
    }
    return true;
}

// Batched KV cache append for prefill: appends multiple layers' K/V in one submission.
// layers/pos/ks/vs arrays must have the same length (num_layers).
//
// Resident-prefix short circuit: when every (layer, position) the batch would write is
// already recorded resident - the requested range [first_pos, first_pos + count) for
// every layer present in the batch - the bytes are already in VRAM and the whole
// submission is skipped. This is what makes restoring a cached prompt prefix before
// decode free once it has landed in the device cache.
bool kv_cache_append_batched_locked(State& s,
                                    const std::size_t* layers, std::size_t num_layers,
                                    const std::size_t* positions,
                                    const float** ks, const float** vs,
                                    std::size_t kv_heads, std::size_t head_dim) {
    if (const char* trace = std::getenv("ZEN_D3D12_TRACE"); trace && trace[0] == '1') {
        std::printf("[d3d12] batched kv append: num_layers=%zu\n", num_layers);
    }
    if (!s.kcache || num_layers == 0) return false;
    if (s.kv_heads != kv_heads || s.kv_head_dim != head_dim) return false;
    if (!positions) return false;

    // NOTE: deliberately NO resident-prefix skip here. The resident record exists
    // only to answer kv_cache_prefix_resident for the runtime's cache-hit fast path
    // (which skips the whole re-append call). An append submitted to this function
    // is an unconditional overwrite request � prefill re-writes positions with
    // different K/V every run, and silently dropping those writes corrupts the
    // cache (stale-key attention, wrong generations). Under-reports on purpose.
    for (std::size_t i = 0; i < num_layers; ++i) {
        if (layers[i] >= s.kv_layers) return false;
        if (positions[i] >= s.kv_context) return false;
    }

    const std::size_t kv_bytes = kv_heads * head_dim * sizeof(float);
    const std::size_t total_bytes = num_layers * kv_bytes * 2;
    if (!reserve_scratch(s, total_bytes, total_bytes)) return false;

    // Pack all K/V into staging buffer
    std::uint8_t* dst = static_cast<std::uint8_t*>(s.x_cpu);
    // Coalesce entries whose host K/V rows are physically contiguous and whose
    // destination positions ascend by one. Prefill appends T whole rows of one
    // layer at consecutive positions, so the 2*T 4 KiB copies per layer collapse
    // to 2 copies of T*kv_bytes: recording 1024 CopyBufferRegion calls cost more
    // than the transfer itself (~2 us of CPU per call, measured at 4.1 ms/layer).
    // Non-contiguous batches (restore paths) keep one run per entry.
    const std::size_t kv_floats = kv_heads * head_dim;
    struct KvRun { std::size_t layer, pos, count; const float* k; const float* v; };
    std::vector<KvRun> runs;
    runs.reserve(num_layers);
    for (std::size_t i = 0; i < num_layers;) {
        KvRun r{layers[i], positions[i], 1, ks[i], vs[i]};
        while (i + r.count < num_layers &&
               layers[i + r.count] == r.layer &&
               positions[i + r.count] == r.pos + r.count &&
               ks[i + r.count] == r.k + r.count * kv_floats &&
               vs[i + r.count] == r.v + r.count * kv_floats) {
            ++r.count;
        }
        runs.push_back(r);
        i += r.count;
    }

    std::uint8_t* const staging = static_cast<std::uint8_t*>(s.x_cpu);
    std::vector<std::size_t> k_off(runs.size()), v_off(runs.size());
    for (std::size_t i = 0; i < runs.size(); ++i) {
        k_off[i] = static_cast<std::size_t>(dst - staging);
        const std::size_t n = runs[i].count * kv_bytes;
        std::memcpy(dst, runs[i].k, n);
        dst += n;
    }
    for (std::size_t i = 0; i < runs.size(); ++i) {
        v_off[i] = static_cast<std::size_t>(dst - staging);
        const std::size_t n = runs[i].count * kv_bytes;
        std::memcpy(dst, runs[i].v, n);
        dst += n;
    }

    // Same-queue append: see kv_cache_append_locked for why the copy queue is not
    // usable here. The caches live in UNORDERED_ACCESS, so the COPY_DEST cycles run
    // from there.
    s.allocator->Reset();
    s.list->Reset(s.allocator.Get(), nullptr);
    transition(s, s.kcache.Get(), D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
               D3D12_RESOURCE_STATE_COPY_DEST);
    transition(s, s.vcache.Get(), D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
               D3D12_RESOURCE_STATE_COPY_DEST);

    const std::size_t layer_stride = s.kv_heads * s.kv_context * s.kv_head_dim * sizeof(float);
    for (std::size_t i = 0; i < runs.size(); ++i) {
        const std::size_t dst_offset = runs[i].layer * layer_stride + runs[i].pos * kv_bytes;
        const std::size_t n = runs[i].count * kv_bytes;
        s.list->CopyBufferRegion(s.kcache.Get(), dst_offset, s.xbuf.Get(), k_off[i], n);
        s.list->CopyBufferRegion(s.vcache.Get(), dst_offset, s.xbuf.Get(), v_off[i], n);
    }

    transition(s, s.kcache.Get(), D3D12_RESOURCE_STATE_COPY_DEST,
               D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
    transition(s, s.vcache.Get(), D3D12_RESOURCE_STATE_COPY_DEST,
               D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
    s.list->Close();

    if (!execute_and_wait(s)) {
        return false;
    }
    for (std::size_t i = 0; i < num_layers; ++i) {
        kv_resident_merge(s, layers[i], positions[i], 1);
    }
    return true;
}

bool kv_cache_append_batched(const std::size_t* layers, std::size_t num_layers,
                             const std::size_t* positions,
                             const float** ks, const float** vs,
                             std::size_t kv_heads, std::size_t head_dim) noexcept {
    State& s = state();
    std::lock_guard<std::mutex> lock(s.mutex);
    if (!init_locked(s)) return false;
    if (!kv_cache_append_batched_locked(s, layers, num_layers, positions, ks, vs, kv_heads, head_dim)) {
        ++s.stats.fallbacks;
        return false;
    }
    return true;
}

bool attention_block(const float* q, const float* k, const float* v, const float* cos,
                     const float* sin, float* out, std::size_t heads, std::size_t kv_heads,
                     std::size_t head_dim, std::size_t pairs, std::size_t layer,
                     std::size_t pos, std::size_t first_pos,
                     bool interleaved_pairs) noexcept {
    State& s = state();
    std::lock_guard<std::mutex> lock(s.mutex);
    if (!init_locked(s)) {
        return false;
    }
    if (!attn_block_locked(s, q, k, v, cos, sin, heads, kv_heads, head_dim, pairs, layer, pos,
                           first_pos, out, interleaved_pairs)) {
        ++s.stats.fallbacks;
        return false;
    }
    return true;
}

bool rms_norm_locked(State& s, const float* x, const float* weight, float* y, std::size_t rows,
                     std::size_t columns, float epsilon) {
    if (rows == 0 || columns == 0) {
        return false;
    }
    const std::size_t bytes = rows * columns * sizeof(float);
    if (!reserve_scratch(s, bytes, bytes)) {
        return false;
    }
    std::memcpy(s.x_cpu, x, bytes);

    const std::size_t weight_bytes = columns * sizeof(float);
    if (weight_bytes > s.w_cap) {
        s.wbuf.Reset();
        s.wbuf = create_buffer(s.device.Get(), weight_bytes, upload_heap_type(),
                               upload_heap_state());
        if (!s.wbuf || FAILED(s.wbuf->Map(0, nullptr, &s.w_cpu))) {
            s.w_cap = 0;
            return false;
        }
        s.w_cap = weight_bytes;
    }
    std::memcpy(s.w_cpu, weight, weight_bytes);

    auto* params = reinterpret_cast<RmsParams*>(static_cast<std::uint8_t*>(s.params_cpu) + 256);
    params->count = static_cast<std::uint32_t>(columns);
    params->rows = static_cast<std::uint32_t>(rows);
    params->epsilon = epsilon;
    params->pad = 0;

    s.allocator->Reset();
    s.list->Reset(s.allocator.Get(), s.pso_rms.Get());
    s.list->SetComputeRootSignature(s.root.Get());
    s.list->SetComputeRootConstantBufferView(0, s.params->GetGPUVirtualAddress() + 256);
    s.list->SetComputeRootShaderResourceView(1, s.xbuf->GetGPUVirtualAddress());
    s.list->SetComputeRootShaderResourceView(2, s.wbuf->GetGPUVirtualAddress());
    s.list->SetComputeRootUnorderedAccessView(5, s.ybuf->GetGPUVirtualAddress());

    // One workgroup per row, exactly as rmsnorm.hlsl assumes. Without this call the
    // kernel never ran and the readback returned the zero-initialised buffer.
    s.current_comp = Comp::Norms;
    if (s.trace) {
        s.list->EndQuery(s.ts_heap.Get(), D3D12_QUERY_TYPE_TIMESTAMP, 0);
    }
    s.list->Dispatch(static_cast<UINT>(rows), 1, 1);
    if (s.trace) {
        s.list->EndQuery(s.ts_heap.Get(), D3D12_QUERY_TYPE_TIMESTAMP, 1);
        s.list->ResolveQueryData(s.ts_heap.Get(), D3D12_QUERY_TYPE_TIMESTAMP, 0, 2,
                                 s.ts_read.Get(), 0);
    }

    D3D12_RESOURCE_BARRIER barrier{};
    barrier.Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
    barrier.Transition.pResource = s.ybuf.Get();
    barrier.Transition.Subresource = D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES;
    barrier.Transition.StateBefore = D3D12_RESOURCE_STATE_UNORDERED_ACCESS;
    barrier.Transition.StateAfter = D3D12_RESOURCE_STATE_COPY_SOURCE;
    s.list->ResourceBarrier(1, &barrier);
    s.list->CopyBufferRegion(s.yread.Get(), 0, s.ybuf.Get(), 0, bytes);
    barrier.Transition.StateBefore = D3D12_RESOURCE_STATE_COPY_SOURCE;
    barrier.Transition.StateAfter = D3D12_RESOURCE_STATE_UNORDERED_ACCESS;
    s.list->ResourceBarrier(1, &barrier);
    s.list->Close();

    if (!execute_and_wait(s)) {
        return false;
    }

    void* mapped = nullptr;
    const D3D12_RANGE read_range{0, bytes};
    if (FAILED(s.yread->Map(0, &read_range, &mapped))) {
        return false;
    }
    if (s.trace) {
        std::uint64_t dev = 0;
        accumulate_gpu_us(s, dev, 0, 1);
        note_dev(s, Comp::Norms, dev);
    }
    std::memcpy(y, mapped, bytes);
    const D3D12_RANGE written{0, 0};
    s.yread->Unmap(0, &written);
    ++s.stats.dispatches;
    return true;
}

bool rms_norm(const float* x, const float* weight, float* y, std::size_t rows,
              std::size_t columns, float epsilon) noexcept {
    State& s = state();
    std::lock_guard<std::mutex> lock(s.mutex);
    if (!init_locked(s)) {
        return false;
    }
    if (!rms_norm_locked(s, x, weight, y, rows, columns, epsilon)) {
        ++s.stats.fallbacks;
        return false;
    }
    return true;
}

bool gemv_q8_0_ffn(const std::uint8_t* gate, const std::uint8_t* up, const std::uint8_t* down,
                   const float* x, float* y, std::size_t ffn_rows, std::size_t columns,
                   std::size_t out_rows) noexcept {
    State& s = state();
    std::lock_guard<std::mutex> lock(s.mutex);
    if (!init_locked(s)) {
        return false;
    }
    if (!gemv_ffn_locked(s, gate, up, down, x, y, ffn_rows, columns, out_rows)) {
        ++s.stats.fallbacks;
        return false;
    }
    return true;
}

void release_q8_0_weights(const std::uint8_t* weights) noexcept {
    if (!weights) return;
    State& s=state(); std::lock_guard<std::mutex> lock(s.mutex);
    release_fused_mat(s, weights);
    auto it=s.weights.find(weights);
    if (it!=s.weights.end() && it->second.kind==0) {
        if (s.trace) {
            std::printf("[d3d12] free va=0x%llx bytes=%llu (q8_0 weights)\n",
                        static_cast<unsigned long long>(it->second.quants->GetGPUVirtualAddress()),
                        static_cast<unsigned long long>(it->second.quants->GetDesc().Width));
            std::fflush(stdout);
        }
        s.weight_bytes-=it->second.quants->GetDesc().Width;
        s.weights.erase(it);
        s.stats.weight_bytes=s.weight_bytes;
        // Reloading a model releases the old one first, so a fresh load must report its
        // growth again instead of staying silent at the band the previous model reached.
    }
    if (s.weights.empty() && s.fused_mats.empty()) s.budget_band = 0;
}

void release_kquant_weights(const std::uint8_t* weights) noexcept {
    if (!weights) return;
    State& s=state(); std::lock_guard<std::mutex> lock(s.mutex);
    auto it=s.weights.find(weights);
    if (it!=s.weights.end() && (it->second.kind==4 || it->second.kind==5)) {
        if (s.trace) {
            std::printf("[d3d12] free va=0x%llx bytes=%llu (kquant weights)\n",
                        static_cast<unsigned long long>(it->second.quants->GetGPUVirtualAddress()),
                        static_cast<unsigned long long>(it->second.quants->GetDesc().Width));
            std::fflush(stdout);
        }
        s.weight_bytes-=it->second.quants->GetDesc().Width;
        s.weights.erase(it);
        s.stats.weight_bytes=s.weight_bytes;
        // Reloading a model releases the old one first, so a fresh load must report its
        // growth again instead of staying silent at the band the previous model reached.
    }
    if (s.weights.empty() && s.fused_mats.empty()) s.budget_band = 0;
}

bool gemm_kquant(const std::uint8_t* weights, const float* input, float* output,
                 std::size_t tokens, std::size_t rows, std::size_t columns, bool q5) noexcept {
    if (!weights || !input || !output || !tokens || !rows || !columns || columns%256) return false;
    // Shader uses 32-bit byte offsets and D3D12 permits at most 65535 groups
    // in each dispatch dimension. Check before any multiplication/cast.
    constexpr std::size_t max_bytes=std::numeric_limits<std::uint32_t>::max();
    const std::size_t block_bytes=q5?176u:144u;
    const std::size_t blocks=columns/256;
    if (rows > 65535u*8u || tokens > 65535u*4u ||
        blocks > max_bytes/block_bytes || rows > max_bytes/(blocks*block_bytes) ||
        columns > max_bytes/sizeof(float) || tokens > max_bytes/(columns*sizeof(float)) ||
        rows > max_bytes/sizeof(float) || tokens > max_bytes/(rows*sizeof(float))) return false;
    State& s=state(); std::lock_guard<std::mutex> lock(s.mutex);
    if (!init_locked(s)) return false;
    if (!gemm_kquant_locked(s,weights,input,output,tokens,rows,columns,q5?5u:4u)) {
        ++s.stats.fallbacks; return false;
    }
    return true;
}

static bool gemm_quant_native(const std::uint8_t* weights, const float* input, float* output,
                              std::size_t tokens, std::size_t rows, std::size_t columns,
                              unsigned kind) noexcept {
    const std::size_t elem = (kind == 1u) ? 128u : 256u;
    const std::size_t blk  = (kind == 1u) ? 24u  : 216u;
    if (!weights || !input || !output || !tokens || !rows || !columns || columns % elem) return false;
    constexpr std::size_t max_bytes=std::numeric_limits<std::uint32_t>::max();
    const std::size_t blocks=columns/elem;
    if (rows > 65535u*8u || tokens > 65535u*4u ||
        blocks > max_bytes/blk || rows > max_bytes/(blocks*blk) ||
        columns > max_bytes/sizeof(float) || tokens > max_bytes/(columns*sizeof(float)) ||
        rows > max_bytes/sizeof(float) || tokens > max_bytes/(rows*sizeof(float))) return false;
    State& s=state(); std::lock_guard<std::mutex> lock(s.mutex);
    if (!init_locked(s)) return false;
    if (!gemm_kquant_locked(s,weights,input,output,tokens,rows,columns,kind)) {
        ++s.stats.fallbacks; return false;
    }
    return true;
}

bool gemm_q1_0(const std::uint8_t* weights, const float* input, float* output,
               std::size_t tokens, std::size_t rows, std::size_t columns) noexcept {
    return gemm_quant_native(weights,input,output,tokens,rows,columns,1u);
}
bool gemm_q6_k(const std::uint8_t* weights, const float* input, float* output,
               std::size_t tokens, std::size_t rows, std::size_t columns) noexcept {
    return gemm_quant_native(weights,input,output,tokens,rows,columns,6u);
}

bool gemv_q8_0(const std::uint8_t* weights, const float* x, float* y, std::size_t rows,
               std::size_t columns) noexcept {
    if (rows * columns < kMinElements) {
        return false;
    }
    State& s = state();
    std::lock_guard<std::mutex> lock(s.mutex);
    if (!init_locked(s)) {
        return false;
    }
    if (!gemv_locked(s, weights, x, y, rows, columns)) {
        ++s.stats.fallbacks;
        return false;
    }
    return true;
}

bool gemm_q8_0(const std::uint8_t* weights, const float* input, float* output, std::size_t tokens,
               std::size_t rows, std::size_t columns) noexcept {
    if (tokens * rows * columns < kMinElements) {
        return false;
    }
    State& s = state();
    std::lock_guard<std::mutex> lock(s.mutex);
    if (!init_locked(s)) {
        return false;
    }
    if (!gemm_opted_in()) {
        // Prefill still runs on the CPU, but it is the right place to pay the
        // one-off residency cost: otherwise the first decoded token absorbs it.
        lookup_weights(s, weights, rows, columns);
        return false;
    }
    bool use_rt = gemm_rt_enabled() && s.pso_gemm_rt != nullptr;
    bool ok = false;
    if (use_rt) {
        ok = gemm_rt_locked(s, weights, input, output, tokens, rows, columns);
        if (!ok) {
            ok = gemm_locked(s, weights, input, output, tokens, rows, columns);
        }
    } else {
        ok = gemm_locked(s, weights, input, output, tokens, rows, columns);
    }
    if (!ok) {
        ++s.stats.fallbacks;
        return false;
    }
    return true;
}

bool gemm_q8_0_timed(const std::uint8_t* weights, const float* input, float* output,
                     std::size_t tokens, std::size_t rows, std::size_t columns,
                     std::size_t reps, GemmTiming* timing) noexcept {
    if (timing) {
        *timing = {};
    }
    if (tokens * rows * columns < kMinElements) {
        return false;
    }
    State& s = state();
    std::lock_guard<std::mutex> lock(s.mutex);
    if (!init_locked(s)) {
        return false;
    }
    if (!gemm_opted_in()) {
        lookup_weights(s, weights, rows, columns);
        return false;
    }
    // Same kernel selection as the non-RT branch of gemm_q8_0, so what is measured here
    // is what production runs. The opt-in RT variant is not instrumented; its callers
    // get samples == 0 rather than a number that silently describes another kernel.
    if (!gemm_locked(s, weights, input, output, tokens, rows, columns,
                     reps ? reps : 1u, timing)) {
        ++s.stats.fallbacks;
        return false;
    }
    return true;
}

// ---------------------------------------------------------------------------
// Fused FFN half of a transformer layer.
//
// One command list performs: attn_output matvec, residual add, FFN RMSNorm,
// gate|up matvecs, SiLU multiply, down matvec, residual add, then one readback.
// That replaces a matvec submission, a host-side add, a host-side norm, an FFN
// submission and another host-side add.
//
// Two device buffers alternate roles so that no dispatch both reads and writes the
// same resource: a dispatch that consumes a buffer needs it in
// NON_PIXEL_SHADER_RESOURCE, while the one it writes to stays UNORDERED_ACCESS.
// A and B swap roles at every step, and each swap is an explicit full-resource
// transition between dispatches.
namespace {

bool ensure_upload(ComPtr<ID3D12Resource>& buf, void*& cpu, std::size_t& cap,
                   ID3D12Device* device, std::size_t bytes) {
    if (buf && bytes <= cap) {
        return true;
    }
    buf.Reset();
    buf = create_buffer(device, bytes, upload_heap_type(), upload_heap_state());
    if (!buf || FAILED(buf->Map(0, nullptr, &cpu))) {
        cap = 0;
        return false;
    }
    cap = bytes;
    return true;
}

}  // namespace

bool ffn_residual_fused_locked(State& s, const std::uint8_t* attn_out_w, const std::uint8_t* gate_w,
                               const std::uint8_t* up_w, const std::uint8_t* down_w,
                               const float* norm_weight, const float* x, const float* attn_out,
                               float* out, std::size_t hidden, std::size_t attn_width,
                               std::size_t ffn_rows, float epsilon) {
    if (!hidden || !attn_width || !ffn_rows) {
        return false;
    }
    if (attn_width % kElemsPerBlock || hidden % kElemsPerBlock || ffn_rows % kElemsPerBlock) {
        return false;
    }

    // Resolve every tensor first so a residency eviction cannot invalidate a buffer
    // that an already-recorded dispatch is still reading.
    ComPtr<ID3D12Resource> ao_q, g_q, u_q, d_q;
    std::uint64_t ao_s = 0, g_s = 0, u_s = 0, d_s = 0;
    if (WeightEntry* e = lookup_weights(s, attn_out_w, hidden, attn_width)) {
        ao_q = e->quants;
        ao_s = e->scales_va;
    } else {
        return false;
    }
    if (WeightEntry* e = lookup_weights(s, gate_w, ffn_rows, hidden)) {
        g_q = e->quants;
        g_s = e->scales_va;
    } else {
        return false;
    }
    if (WeightEntry* e = lookup_weights(s, up_w, ffn_rows, hidden)) {
        u_q = e->quants;
        u_s = e->scales_va;
    } else {
        return false;
    }
    if (WeightEntry* e = lookup_weights(s, down_w, hidden, ffn_rows)) {
        d_q = e->quants;
        d_s = e->scales_va;
    } else {
        return false;
    }

    constexpr std::uint64_t kAlign = 256u;
    auto span = [](std::uint64_t bytes) { return (bytes + kAlign - 1) & ~(kAlign - 1); };
    const std::uint64_t hidden_span = span(hidden * sizeof(float));
    const std::uint64_t ffn_span = span(ffn_rows * sizeof(float));

    // A (ybuf): attn projection, normed activation, SiLU result, final output.
    const std::uint64_t a_t0 = 0;
    const std::uint64_t a_h2 = hidden_span;
    const std::uint64_t a_f = a_h2 + hidden_span;
    const std::uint64_t a_fin = a_f + ffn_span;
    const std::uint64_t a_total = a_fin + hidden_span;

    // B (fbuf): residual base, gate, up, down projection.
    const std::uint64_t b_h1 = 0;
    const std::uint64_t b_g = hidden_span;
    const std::uint64_t b_u = b_g + ffn_span;
    const std::uint64_t b_d = b_u + ffn_span;
    const std::uint64_t b_total = b_d + hidden_span;

    if (!reserve_scratch(s, attn_width * sizeof(float), a_total)) {
        return false;
    }
    if (!s.fbuf || b_total > s.f_cap) {
        s.fbuf.Reset();
        s.fbuf = create_buffer(s.device.Get(), b_total, D3D12_HEAP_TYPE_DEFAULT,
                               D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                               D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS);
        if (!s.fbuf) {
            s.f_cap = 0;
            return false;
        }
        s.f_cap = static_cast<std::size_t>(b_total);
    }

    const std::size_t hidden_bytes = hidden * sizeof(float);
    if (!ensure_upload(s.wbuf, s.w_cpu, s.w_cap, s.device.Get(), hidden_bytes) ||
        !ensure_upload(s.nbuf, s.n_cpu, s.n_cap, s.device.Get(), hidden_bytes)) {
        return false;
    }
    std::memcpy(s.x_cpu, attn_out, attn_width * sizeof(float));
    std::memcpy(s.w_cpu, x, hidden_bytes);
    std::memcpy(s.n_cpu, norm_weight, hidden_bytes);

    constexpr std::uint64_t kParamOffset = 512;
    const std::uint64_t addn0 = 512 + 256 * kMaxBatch;
    const std::uint64_t addn1 = addn0 + 256;
    auto* base = static_cast<std::uint8_t*>(s.params_cpu);
    auto write_gemv = [&](std::uint64_t slot, std::size_t rows, std::size_t cols) {
        auto* params = reinterpret_cast<GemvParams*>(base + slot);
        params->rows = static_cast<std::uint32_t>(rows);
        params->blocks_per_row = static_cast<std::uint32_t>(cols / kElemsPerBlock);
        params->rows_per_group = kRowsPerGroup;
        params->reserved = 0;
    };
    auto write_addn = [&](std::uint64_t slot, std::size_t count) {
        auto* params = reinterpret_cast<AddnParams*>(base + slot);
        params->count = static_cast<std::uint32_t>(count);
        params->pad0 = params->pad1 = params->pad2 = 0;
    };

    write_gemv(0, hidden, attn_width);
    write_gemv(kParamOffset, ffn_rows, hidden);
    write_gemv(kParamOffset + 256, ffn_rows, hidden);
    write_gemv(kParamOffset + 768, hidden, ffn_rows);
    write_addn(addn0, hidden);
    write_addn(addn1, hidden);
    auto* rms = reinterpret_cast<RmsParams*>(base + 256);
    rms->count = static_cast<std::uint32_t>(hidden);
    rms->rows = 1;
    rms->epsilon = epsilon;
    rms->pad = 0;
    auto* silu = reinterpret_cast<SiluParams*>(base + kParamOffset + 512);
    silu->count = static_cast<std::uint32_t>(ffn_rows);
    silu->pad0 = silu->pad1 = silu->pad2 = 0;

    const std::uint64_t params_base = s.params->GetGPUVirtualAddress();
    const std::uint64_t a_base = s.ybuf->GetGPUVirtualAddress();
    const std::uint64_t b_base = s.fbuf->GetGPUVirtualAddress();

    const UINT attn_groups = static_cast<UINT>((hidden + kRowsPerGroup - 1) / kRowsPerGroup);
    const UINT ffn_groups = static_cast<UINT>((ffn_rows + kRowsPerGroup - 1) / kRowsPerGroup);
    const UINT down_groups = static_cast<UINT>((hidden + kRowsPerGroup - 1) / kRowsPerGroup);
    const UINT silu_groups = static_cast<UINT>((ffn_rows + 255) / 256);

    s.allocator->Reset();
    s.list->Reset(s.allocator.Get(), s.pso_gemv.Get());
    s.list->SetComputeRootSignature(s.root.Get());
    // Stamp 0 brackets the whole 8-dispatch run so the trace can tell real device
    // work from fence latency; stamp 1 closes before the readback copy.
    if (s.trace) {
        s.list->EndQuery(s.ts_heap.Get(), D3D12_QUERY_TYPE_TIMESTAMP, 0);
    }

    // 1. attn_output matvec: A.t0 = W @ att
    s.list->SetComputeRootConstantBufferView(0, params_base);
    s.list->SetComputeRootShaderResourceView(1, ao_q->GetGPUVirtualAddress());
    s.list->SetComputeRootShaderResourceView(2, ao_s);
    s.list->SetComputeRootShaderResourceView(3, s.xbuf->GetGPUVirtualAddress());
    s.list->SetComputeRootUnorderedAccessView(5, a_base + a_t0);
    s.list->Dispatch(attn_groups, 1, 1);

    // 2. residual: B.h1 = A.t0 + x  (addn reads A.t0, so A becomes an SRV)
    transition(s, s.ybuf.Get(), D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
               D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
    s.list->SetPipelineState(s.pso_addn.Get());
    s.list->SetComputeRootConstantBufferView(0, params_base + addn0);
    s.list->SetComputeRootShaderResourceView(1, a_base + a_t0);
    s.list->SetComputeRootShaderResourceView(2, s.wbuf->GetGPUVirtualAddress());
    s.list->SetComputeRootUnorderedAccessView(5, b_base + b_h1);
    s.list->Dispatch(static_cast<UINT>((hidden + 255) / 256), 1, 1);

    // 3. FFN norm: A.h2 = rmsnorm(B.h1) * w  (B becomes the SRV, A the writer)
    transition(s, s.fbuf.Get(), D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
               D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
    transition(s, s.ybuf.Get(), D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
               D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
    s.list->SetPipelineState(s.pso_rms.Get());
    s.list->SetComputeRootConstantBufferView(0, params_base + 256);
    s.list->SetComputeRootShaderResourceView(1, b_base + b_h1);
    s.list->SetComputeRootShaderResourceView(2, s.nbuf->GetGPUVirtualAddress());
    s.list->SetComputeRootUnorderedAccessView(5, a_base + a_h2);
    s.list->Dispatch(1, 1, 1);

    // 4/5. gate and up matvecs from the normed activation into B.
    transition(s, s.ybuf.Get(), D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
               D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
    transition(s, s.fbuf.Get(), D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
               D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
    s.list->SetPipelineState(s.pso_gemv.Get());
    s.list->SetComputeRootConstantBufferView(0, params_base + kParamOffset);
    s.list->SetComputeRootShaderResourceView(1, g_q->GetGPUVirtualAddress());
    s.list->SetComputeRootShaderResourceView(2, g_s);
    s.list->SetComputeRootShaderResourceView(3, a_base + a_h2);
    s.list->SetComputeRootUnorderedAccessView(5, b_base + b_g);
    s.list->Dispatch(ffn_groups, 1, 1);

    s.list->SetComputeRootConstantBufferView(0, params_base + kParamOffset + 256);
    s.list->SetComputeRootShaderResourceView(1, u_q->GetGPUVirtualAddress());
    s.list->SetComputeRootShaderResourceView(2, u_s);
    s.list->SetComputeRootUnorderedAccessView(5, b_base + b_u);
    s.list->Dispatch(ffn_groups, 1, 1);

    // 6. SiLU(gate)*up into A.f  (B becomes the SRV again)
    transition(s, s.fbuf.Get(), D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
               D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
    transition(s, s.ybuf.Get(), D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
               D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
    s.list->SetPipelineState(s.pso_silu.Get());
    s.list->SetComputeRootConstantBufferView(0, params_base + kParamOffset + 512);
    s.list->SetComputeRootShaderResourceView(1, b_base + b_g);
    s.list->SetComputeRootShaderResourceView(2, b_base + b_u);
    s.list->SetComputeRootUnorderedAccessView(5, a_base + a_f);
    s.list->Dispatch(silu_groups, 1, 1);

    // 7. down matvec: B.d = W_down @ A.f
    transition(s, s.ybuf.Get(), D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
               D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
    transition(s, s.fbuf.Get(), D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
               D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
    s.list->SetPipelineState(s.pso_gemv.Get());
    s.list->SetComputeRootConstantBufferView(0, params_base + kParamOffset + 768);
    s.list->SetComputeRootShaderResourceView(1, d_q->GetGPUVirtualAddress());
    s.list->SetComputeRootShaderResourceView(2, d_s);
    s.list->SetComputeRootShaderResourceView(3, a_base + a_f);
    s.list->SetComputeRootUnorderedAccessView(5, b_base + b_d);
    s.list->Dispatch(down_groups, 1, 1);

    // 8. final residual: A.fin = B.h1 + B.d
    transition(s, s.fbuf.Get(), D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
               D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
    transition(s, s.ybuf.Get(), D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
               D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
    s.list->SetPipelineState(s.pso_addn.Get());
    s.list->SetComputeRootConstantBufferView(0, params_base + addn1);
    s.current_comp = Comp::FfnFused;
    s.list->SetComputeRootShaderResourceView(1, b_base + b_d);
    s.list->SetComputeRootShaderResourceView(2, b_base + b_h1);
    s.list->SetComputeRootUnorderedAccessView(5, a_base + a_fin);
    s.list->Dispatch(static_cast<UINT>((hidden + 255) / 256), 1, 1);

    if (s.trace) {
        s.list->EndQuery(s.ts_heap.Get(), D3D12_QUERY_TYPE_TIMESTAMP, 1);
    }
    transition(s, s.ybuf.Get(), D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
               D3D12_RESOURCE_STATE_COPY_SOURCE);
    s.list->CopyBufferRegion(s.yread.Get(), 0, s.ybuf.Get(), a_fin, hidden_bytes);
    transition(s, s.ybuf.Get(), D3D12_RESOURCE_STATE_COPY_SOURCE,
               D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
    if (s.trace) {
        s.list->EndQuery(s.ts_heap.Get(), D3D12_QUERY_TYPE_TIMESTAMP, 2);
        s.list->ResolveQueryData(s.ts_heap.Get(), D3D12_QUERY_TYPE_TIMESTAMP, 0, 3,
                                 s.ts_read.Get(), 0);
    }
    s.list->Close();

    if (!execute_and_wait(s)) {
        return false;
    }

    void* mapped = nullptr;
    const D3D12_RANGE read_range{0, hidden_bytes};
    if (FAILED(s.yread->Map(0, &read_range, &mapped))) {
        return false;
    }
    {
        std::uint64_t dev = 0;
        accumulate_gpu_us(s, dev, 0, 1);
        note_dev(s, Comp::FfnFused, dev);
    }
    std::memcpy(out, mapped, hidden_bytes);
    const D3D12_RANGE written{0, 0};
    s.yread->Unmap(0, &written);
    s.stats.dispatches += 8;
    ++s.stats.batches;
    return true;
}

// ---------------------------------------------------------------------------
// Pipelined multi-layer decode: records all layers into command lists, submits
// them as a batch, then waits once. Keeps intermediate activations in VRAM.
// GPU-to-GPU for intermediate layers, only final output read back to host.
// Returns false on any failure (caller falls back to per-layer path).
bool layer_decode_pipeline(const LayerDecodeParams* layers, std::size_t num_layers,
                           const float* input, float* output,
                           std::size_t hidden, std::size_t heads, std::size_t kv_heads,
                           std::size_t head_dim, std::size_t ffn_rows, float epsilon) noexcept {
    return layer_decode_pipeline(layers, num_layers, input, output, hidden, heads, kv_heads,
                                 head_dim, ffn_rows, epsilon, nullptr);
}

bool layer_decode_pipeline(const LayerDecodeParams* layers, std::size_t num_layers,
                           const float* input, float* output,
                           std::size_t hidden, std::size_t heads, std::size_t kv_heads,
                           std::size_t head_dim, std::size_t ffn_rows, float epsilon,
                           const LmHeadFuse* lm_head) noexcept {
    if (num_layers == 0 || num_layers > 64) return false;
    State& s = state();
    std::lock_guard<std::mutex> lock(s.mutex);
    if (!init_locked(s)) return false;

    const std::size_t q_width = heads * head_dim;
    const std::size_t kv_width = kv_heads * head_dim;
    if (!hidden || !q_width || !kv_width || !ffn_rows) return false;
    if (hidden % kElemsPerBlock || ffn_rows % kElemsPerBlock || q_width % kElemsPerBlock ||
        kv_width % kElemsPerBlock) return false;
    if (!s.kcache || layers[0].layer >= s.kv_layers || layers[0].pos >= s.kv_context ||
        s.kv_heads != kv_heads || s.kv_head_dim != head_dim) {
        if (const char* trace = std::getenv("ZEN_D3D12_TRACE"); trace && trace[0] == '1') {
            std::printf("[d3d12] pipeline: early fail - kcache=%p layer0.layer=%zu kv_layers=%zu pos=%zu kv_ctx=%zu kv_heads=%zu/%zu head_dim=%zu/%zu\n",
                (void*)s.kcache.Get(), layers[0].layer, s.kv_layers, layers[0].pos, s.kv_context,
                s.kv_heads, kv_heads, s.kv_head_dim, head_dim);
        }
        return false;
    }

    // Verify all layers have consistent parameters
    for (std::size_t i = 1; i < num_layers; ++i) {
        if (layers[i].layer != layers[0].layer + i ||
            layers[i].pos != layers[0].pos ||
            layers[i].first_pos != layers[0].first_pos) {
            if (const char* trace = std::getenv("ZEN_D3D12_TRACE"); trace && trace[0] == '1') {
                std::printf("[d3d12] pipeline: param mismatch at layer %zu: layer=%zu pos=%zu first_pos=%zu vs layer0 layer=%zu pos=%zu first_pos=%zu\n",
                    i, layers[i].layer, layers[i].pos, layers[i].first_pos,
                    layers[0].layer, layers[0].pos, layers[0].first_pos);
            }
            return false;
        }
    }

    if (const char* trace = std::getenv("ZEN_D3D12_TRACE"); trace && trace[0] == '1') {
        std::printf("[d3d12] pipeline: START num_layers=%zu hidden=%zu heads=%zu kv_heads=%zu head_dim=%zu ffn_rows=%zu\n",
            num_layers, hidden, heads, kv_heads, head_dim, ffn_rows);
    }

    // Resolve all weights upfront (prevents residency eviction during recording)
    const auto bind_start = std::chrono::steady_clock::now();
    struct LayerWeights {
        ComPtr<ID3D12Resource> qq, kq, vq, oq, gq, uq, dq_;
        std::uint64_t qs=0, ks=0, vs=0, os_=0, gs=0, us=0, ds=0;
    };
    std::vector<LayerWeights> lw(num_layers);
    auto bind = [&](const std::uint8_t* w, std::size_t rows, std::size_t cols,
                    ComPtr<ID3D12Resource>& q, std::uint64_t& sc) {
        WeightEntry* e = lookup_weights(s, w, rows, cols);
        if (!e) return false;
        q = e->quants;
        sc = e->scales_va;
        return true;
    };
    for (std::size_t li = 0; li < num_layers; ++li) {
        const auto& p = layers[li];
        if (!bind(p.q_w, q_width, hidden, lw[li].qq, lw[li].qs) ||
            !bind(p.k_w, kv_width, hidden, lw[li].kq, lw[li].ks) ||
            !bind(p.v_w, kv_width, hidden, lw[li].vq, lw[li].vs) ||
            !bind(p.o_w, hidden, q_width, lw[li].oq, lw[li].os_) ||
            !bind(p.gate_w, ffn_rows, hidden, lw[li].gq, lw[li].gs) ||
            !bind(p.up_w, ffn_rows, hidden, lw[li].uq, lw[li].us) ||
            !bind(p.down_w, hidden, ffn_rows, lw[li].dq_, lw[li].ds)) {
            if (const char* trace = std::getenv("ZEN_D3D12_TRACE"); trace && trace[0] == '1') {
                std::printf("[d3d12] pipeline: bind failed at layer %zu\n", li);
            }
            return false;
        }
    }

    constexpr std::uint64_t kAlign = 256u;
    auto span = [](std::uint64_t bytes) { return (bytes + kAlign - 1) & ~(kAlign - 1); };
    const std::uint64_t hidden_span = span(hidden * sizeof(float));
    const std::uint64_t ffn_span = span(ffn_rows * sizeof(float));
    const std::uint64_t q_span = span(q_width * sizeof(float));
    const std::uint64_t kv_span = span(kv_width * sizeof(float));
    const std::size_t hidden_bytes = hidden * sizeof(float);
    const std::size_t kv_bytes = kv_width * sizeof(float);
    const std::size_t tab_bytes = layers[0].pairs * sizeof(float);
    // Each layer gets its own table slice. The stride is 256B-aligned because a
    // root SRV's buffer address must be, and because odd multiples of the raw
    // stride (= pairs*4, only 128B here) would misalign every second layer.
    const std::size_t tab_stride = (tab_bytes + 255u) & ~static_cast<std::size_t>(255u);
    const std::size_t tables_bytes = num_layers * tab_stride;
    const auto bind_done = std::chrono::steady_clock::now();
    const std::size_t scores_floats = heads * s.kv_context;
    const std::size_t att_floats = heads * head_dim;
    const std::size_t datt_bytes = (scores_floats + att_floats) * sizeof(float);

    // --- Fused LM head (ZEN_D3D12_LMFUSE=0 restores the split head) -------------
    // When active, the final rmsnorm, the vocab GEMV and the logits readback are
    // recorded into this same command list after the last layer's addn2, so the token
    // costs one submit+wait instead of two. lm->fused reports what actually happened;
    // every failure below degrades to the caller's own head, never to a wrong answer.
    LmHeadFuse* lm = const_cast<LmHeadFuse*>(lm_head);
    bool lm_active = lm != nullptr && lm_fuse_enabled() && lm->output_norm_w != nullptr &&
                     lm->lm_head_w != nullptr && lm->logits != nullptr && lm->vocab_rows > 0;
    WeightEntry* lm_entry = nullptr;
    std::uint64_t vocab_span = 0;
    std::uint64_t logits_off = 0;
    if (lm_active) {
        // The GEMV dispatches one group per kRowsPerGroup rows; D3D12 caps the group
        // count at 65535. 128256 vocab rows -> 16032 groups, comfortably inside.
        if (lm->vocab_rows / kRowsPerGroup + 1 > 65535) {
            lm_active = false;
        }
    }
    if (lm_active) {
        // Resolve (and upload on first use) the head weights before anything is
        // recorded, exactly like the layer weights above - a residency eviction during
        // recording must not be able to free a bound buffer.
        lm_entry = lookup_weights(s, lm->lm_head_w, lm->vocab_rows, hidden);
        if (!lm_entry) {
            lm_active = false;
        }
    }
    if (lm_active) {
        vocab_span = span(lm->vocab_rows * sizeof(float));
    }
    if (lm) {
        lm->fused = false;
    }

    // Arena A: h, qr, kr, t0, h2, f, fin
    const std::uint64_t a_h = 0;
    const std::uint64_t a_qr = a_h + hidden_span;
    const std::uint64_t a_kr = a_qr + q_span;
    const std::uint64_t a_t0 = a_kr + kv_span;
    const std::uint64_t a_h2 = a_t0 + hidden_span;
    const std::uint64_t a_f = a_h2 + hidden_span;
    const std::uint64_t a_fin = a_f + ffn_span;
    const std::uint64_t a_total = a_fin + hidden_span;

    // Arena B: q, k, v, g, u, d. The DP4A staging buffer (s.qact) is a separate
    // resource, created below.
    const std::uint64_t b_q = 0;
    const std::uint64_t b_k = b_q + q_span;
    const std::uint64_t b_v = b_k + kv_span;
    const std::uint64_t b_g = b_v + kv_span;
    const std::uint64_t b_u = b_g + ffn_span;
    const std::uint64_t b_d = b_u + ffn_span;
    const std::uint64_t b_total = b_d + hidden_span;
    // DP4A staging layout inside s.qact: [int8 acts (1B/elem) | fp32 scales].
    const std::uint64_t qact_max_cols =
        std::max<std::uint64_t>({hidden, ffn_rows, q_width, kv_width});
    const std::uint64_t qact_acts_span = span(qact_max_cols);
    const std::uint64_t qact_scales_span =
        span((qact_max_cols / kElemsPerBlock) * sizeof(float));
    const std::uint64_t qact_total = qact_acts_span + qact_scales_span;

    // Logits from the fused LM head land right behind arena A in ybuf (and at the same
    // offset in the readback heap).
    if (lm_active) {
        logits_off = a_total;
    }

    // Arena C: h1 (residual base)
    if (!s.hbuf || hidden_span > s.h_cap) {
        s.hbuf.Reset();
        s.hbuf = create_buffer(s.device.Get(), hidden_span, D3D12_HEAP_TYPE_DEFAULT,
                               D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                               D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS);
        if (!s.hbuf) { s.h_cap = 0; return false; }
        s.h_cap = static_cast<std::size_t>(hidden_span);
    }
    if (!s.fbuf || b_total > s.f_cap) {
        s.fbuf.Reset();
        s.fbuf = create_buffer(s.device.Get(), b_total, D3D12_HEAP_TYPE_DEFAULT,
                               D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                               D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS);
        if (!s.fbuf) { s.f_cap = 0; return false; }
        s.f_cap = static_cast<std::size_t>(b_total);
    }
    if (!s.qact || qact_total > s.qact_cap) {
        s.qact.Reset();
        s.qact = create_buffer(s.device.Get(), qact_total, D3D12_HEAP_TYPE_DEFAULT,
                               D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                               D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS);
        if (!s.qact) { s.qact_cap = 0; return false; }
        s.qact_cap = static_cast<std::size_t>(qact_total);
    }
    if (!reserve_scratch(s, hidden_bytes, a_total + vocab_span)) return false;
    // One table slice per layer: the record loop writes and per-layer binds
    // tables at li * tab_stride, so the buffers must cover all of them.
    if (!attn_upload(s, s.dcos, s.dcos_cpu, s.dcos_cap, tables_bytes) ||
        !attn_upload(s, s.dsin, s.dsin_cpu, s.dsin_cap, tables_bytes) ||
        !attn_device(s, s.datt, s.datt_cap, datt_bytes)) {
        return false;
    }
    if (!ensure_upload(s.wbuf, s.w_cpu, s.w_cap, s.device.Get(), hidden_bytes)) {
        return false;
    }
    // All 2*num_layers norm rows in one upload table, each at its own offset. The
    // single shared slot (nbuf/wbuf) was memcpy'd once per layer at record time,
    // so by execution time it held the last layer's rows for every layer.
    // Distinct per-layer offsets are safe because no write aliases another.
    // The fused LM head appends the final output_norm row after them.
    const std::size_t nrm_layer_bytes = (2 * num_layers + (lm_active ? 1u : 0u)) * hidden_bytes;
    // Per-head q/k RMS rows (Qwen3) ride behind the layer norms in the same upload
    // table: one head_dim row per tensor per layer, each on a 256B boundary because a
    // root SRV address must be. Enabled only when every layer carries the pair - the
    // kernel is recorded per layer, but a model with the tensors on some layers only
    // would need per-layer slots of both kinds, and no such model exists.
    const bool qk_all =
        std::all_of(layers, layers + num_layers, [](const LayerDecodeParams& l) {
            return l.q_norm_w != nullptr && l.k_norm_w != nullptr;
        });
    const bool qk_enabled = s.pso_qknorm != nullptr && qk_all;
    // Refuse rather than run: a model that normalises q/k on SOME layers only would
    // otherwise get every layer's q/k left unnormalised, which is a wrong answer, not
    // a slower one. No such model is known, but the gate below would silently drop
    // the norm for the layers that have it.
    if (!qk_all && std::any_of(layers, layers + num_layers, [](const LayerDecodeParams& l) {
            return l.q_norm_w != nullptr || l.k_norm_w != nullptr;
        })) {
        if (const char* trace = std::getenv("ZEN_D3D12_TRACE"); trace && trace[0] == '1') {
            std::printf("[d3d12] pipeline: q/k norm present on only some layers - refusing\n");
        }
        return false;
    }
    const std::size_t qk_stride = (head_dim * sizeof(float) + 255u) & ~static_cast<std::size_t>(255u);
    const std::size_t qk_base = (nrm_layer_bytes + 255u) & ~static_cast<std::size_t>(255u);
    const std::size_t nrm_bytes =
        qk_enabled ? qk_base + 2 * num_layers * qk_stride : nrm_layer_bytes;
    if (!ensure_upload(s.nrm, s.nrm_cpu, s.nrm_cap, s.device.Get(), nrm_bytes)) {
        return false;
    }
    for (std::size_t li = 0; li < num_layers; ++li) {
        std::memcpy(static_cast<std::uint8_t*>(s.nrm_cpu) + (2 * li) * hidden_bytes,
                    layers[li].attn_norm_w, hidden_bytes);
        std::memcpy(static_cast<std::uint8_t*>(s.nrm_cpu) + (2 * li + 1) * hidden_bytes,
                    layers[li].ffn_norm_w, hidden_bytes);
    }
    if (lm_active) {
        std::memcpy(static_cast<std::uint8_t*>(s.nrm_cpu) + (2 * num_layers) * hidden_bytes,
                    lm->output_norm_w, hidden_bytes);
    }
    if (qk_enabled) {
        const std::size_t qk_row = head_dim * sizeof(float);
        for (std::size_t li = 0; li < num_layers; ++li) {
            std::memcpy(static_cast<std::uint8_t*>(s.nrm_cpu) + qk_base + (2 * li) * qk_stride,
                        layers[li].q_norm_w, qk_row);
            std::memcpy(static_cast<std::uint8_t*>(s.nrm_cpu) + qk_base + (2 * li + 1) * qk_stride,
                        layers[li].k_norm_w, qk_row);
        }
    }
    // Default-heap staging for the per-layer input copy. The previous version
    // copied each layer's output into s.xbuf, an upload-heap resource, in COPY_DEST
    // state: invalid API usage (upload heaps are never copy destinations) that
    // removed the device with INVALID_CALL on the first pipeline submission. Every
    // layer now reads its input and its residual from s.hin, so the bindings are
    // uniform and layering needs no per-layer state juggling of s.xbuf. Created in
    // NON_PIXEL_SHADER_RESOURCE so each layer's NSR -> COPY_DEST -> NSR cycle is
    // uniform and the call ends in that same state.
    if (!s.hin || hidden_span > s.hin_cap) {
        s.hin.Reset();
        s.hin = create_buffer(s.device.Get(), hidden_span, D3D12_HEAP_TYPE_DEFAULT,
                              D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
                              D3D12_RESOURCE_FLAG_NONE);
        if (!s.hin) { s.hin_cap = 0; return false; }
        s.hin_cap = static_cast<std::size_t>(hidden_span);
    }

    // Upload first layer's input
    std::memcpy(s.x_cpu, input, hidden_bytes);

    // Upload the per-layer cos/sin tables (each at its 256B-aligned slot).
    for (std::size_t li = 0; li < num_layers; ++li) {
        std::memcpy(static_cast<std::uint8_t*>(s.dcos_cpu) + li * tab_stride,
                    layers[li].cos, tab_bytes);
        std::memcpy(static_cast<std::uint8_t*>(s.dsin_cpu) + li * tab_stride,
                    layers[li].sin, tab_bytes);
    }
    // We'll upload norm weights per-layer during recording

    // Stage-1 fused dispatches (ZEN_D3D12_FUSE=1): concatenate q|k|v and gate|up
    // into single multi-row tables, cutting two dispatches per layer and enriching
    // each GEMV's row span. The arena already lays q/k/v and g/u contiguous with
    // no padding, so the fused output writes need no layout change either.
    const bool fuse = [] {
        const char* f = std::getenv("ZEN_D3D12_FUSE");
        return f && f[0] == '1';
    }();
    // KV direct-write (default ON): the rope-k dispatch and the v matvec write the
    // current token's cache rows straight from compute, and attention reads the caches
    // as UAVs, so the per-layer copies and all four cache transitions disappear.
    // ZEN_D3D12_KVDIRECT=0 restores the CopyBufferRegion append path.
    const bool kv_direct = kv_direct_enabled();
    std::vector<FusedMat*> fqkv(num_layers, nullptr), fgu(num_layers, nullptr);
    const std::uint64_t fused_generation = s.residency_generation;
    if (fuse) {
        for (std::size_t li = 0; li < num_layers; ++li) {
            fqkv[li] = ensure_fused_mat(s, layers[li].q_w, hidden,
                                        {{layers[li].q_w, q_width},
                                         {layers[li].k_w, kv_width},
                                         {layers[li].v_w, kv_width}});
            fgu[li] = ensure_fused_mat(s, layers[li].gate_w, hidden,
                                       {{layers[li].gate_w, ffn_rows},
                                        {layers[li].up_w, ffn_rows}});
        }
        // A budget eviction during fused-table construction clears the state-owned map;
        // any earlier pointers in these vectors are then stale. Drop the whole fused
        // attempt for this call and use the per-tensor path instead.
        if (s.residency_generation != fused_generation) {
            std::fill(fqkv.begin(), fqkv.end(), nullptr);
            std::fill(fgu.begin(), fgu.end(), nullptr);
        }
        if (const char* t = std::getenv("ZEN_D3D12_TRACE"); t && t[0] == '1') {
            std::printf("[d3d12] pipeline: fused qkv=%s gu=%s (%zu layers)\n",
                        fqkv[0] ? "ready" : "FAIL", fgu[0] ? "ready" : "FAIL", num_layers);
        }
    }
    // The fused and unfused shapes write DIFFERENT `rows` values into the same shared
    // gemv parameter slots, and the GPU reads those slots at execution time - after
    // every layer's record-time write. A mixed fused/unfused batch would therefore run
    // every dispatch with the last layer's row count, so fusion is all-or-nothing for
    // the whole pipeline call: one layer failing to build its fused table drops the
    // whole batch to the separate per-tensor matvecs.
    const bool fuse_qkv_all =
        std::all_of(fqkv.begin(), fqkv.end(), [](const FusedMat* m) { return m != nullptr; });
    const bool fuse_gu_all =
        std::all_of(fgu.begin(), fgu.end(), [](const FusedMat* m) { return m != nullptr; });

    // Parameter slots for each layer
    auto write_gemv = [&](std::uint64_t slot, std::size_t rows, std::size_t cols) {
        auto* p = reinterpret_cast<GemvParams*>(static_cast<std::uint8_t*>(s.params_cpu) + slot);
        p->rows = static_cast<std::uint32_t>(rows);
        p->blocks_per_row = static_cast<std::uint32_t>(cols / kElemsPerBlock);
        p->rows_per_group = kRowsPerGroup;
        p->reserved = 0;
    };
    auto write_rms = [&](std::uint64_t slot) {
        auto* p = reinterpret_cast<RmsParams*>(static_cast<std::uint8_t*>(s.params_cpu) + slot);
        p->count = static_cast<std::uint32_t>(hidden);
        p->rows = 1;
        p->epsilon = epsilon;
        p->pad = 0;
    };
    // q/k norm reuses RmsParams' layout (count, rows, epsilon, pad): the kernel needs
    // only a row length, a row count and the epsilon.
    auto write_qk = [&](std::uint64_t slot, std::size_t row_len, std::size_t rows) {
        auto* p = reinterpret_cast<RmsParams*>(static_cast<std::uint8_t*>(s.params_cpu) + slot);
        p->count = static_cast<std::uint32_t>(row_len);
        p->rows = static_cast<std::uint32_t>(rows);
        p->epsilon = epsilon;
        p->pad = 0;
    };
    auto write_addn = [&](std::uint64_t slot) {
        auto* p = reinterpret_cast<AddnParams*>(static_cast<std::uint8_t*>(s.params_cpu) + slot);
        p->count = static_cast<std::uint32_t>(hidden);
        p->pad0 = p->pad1 = p->pad2 = 0;
    };
    auto write_silu = [&](std::uint64_t slot) {
        auto* p = reinterpret_cast<SiluParams*>(static_cast<std::uint8_t*>(s.params_cpu) + slot);
        p->count = static_cast<std::uint32_t>(ffn_rows);
        p->pad0 = p->pad1 = p->pad2 = 0;
    };
    auto write_rope = [&](std::uint64_t slot, std::size_t h, std::size_t hd, std::size_t pr,
                          bool adjacent) {
        auto* p = reinterpret_cast<RopeParams*>(static_cast<std::uint8_t*>(s.params_cpu) + slot);
        p->heads = static_cast<std::uint32_t>(h);
        p->head_dim = static_cast<std::uint32_t>(hd);
        p->pairs = static_cast<std::uint32_t>(pr);
        // pad0 = pairing layout: 0 NeoX half-split, 1 llama.cpp NORM adjacent.
        p->pad0 = adjacent ? 1u : 0u;
    };
    auto write_attn = [&](std::uint64_t slot, std::size_t h, std::size_t kh, std::size_t hd,
                          std::size_t ctx, std::size_t fp, std::size_t pos, float inv_sc,
                          std::size_t sc_off, std::size_t out_off, std::size_t kv_base) {
        auto* ap = reinterpret_cast<AttnParams*>(static_cast<std::uint8_t*>(s.params_cpu) + slot);
        ap->heads = static_cast<std::uint32_t>(h);
        ap->kv_heads = static_cast<std::uint32_t>(kh);
        ap->head_dim = static_cast<std::uint32_t>(hd);
        ap->context = static_cast<std::uint32_t>(ctx);
        ap->first_pos = static_cast<std::uint32_t>(fp);
        ap->pos = static_cast<std::uint32_t>(pos);
        ap->scores_off = static_cast<std::uint32_t>(sc_off);
        ap->out_off = static_cast<std::uint32_t>(out_off);
        ap->inv_scale = inv_sc;
        ap->pad0 = ap->pad1 = ap->pad2 = 0.0f;
        ap->kv_base = static_cast<std::uint32_t>(kv_base);
        ap->v_base = static_cast<std::uint32_t>(kv_base);
    };

    // Record every layer into one command list, then submit once.
    const auto record_start = std::chrono::steady_clock::now();
    if (FAILED(s.allocator->Reset())) return false;
    if (FAILED(s.list->Reset(s.allocator.Get(), nullptr))) return false;

    // TRACE-mode device + per-layer brackets. Layout: 0 global start; layers
    // l=0..15 stamp 1+2l (start) and 2+2l (post-attention); 33 global end
    // (after the last readback). 34 of 64 slots. Production skips this: the
    // per-token resolve/map costs a small extra sync the hot path should not pay.
    const bool trace_pipe = [] {
        const char* t = std::getenv("ZEN_D3D12_TRACE");
        return t && t[0] == '1';
    }();
    const bool layer_stamps = [] {
        const char* t = std::getenv("ZEN_D3D12_LAYERSTAMPS");
        return t && t[0] == '1';
    }();
    // TRACE-mode per-op stamps for layer 0: one EndQuery before each of the 17
    // op boundaries, so the attn-half cost can be attributed to individual ops
    // instead of the whole-half buckets.
    const bool op_stamps = [] {
        const char* t = std::getenv("ZEN_D3D12_OPSTAMPS");
        return t && t[0] == '1';
    }();
    // Two independent timestamp regimes share the 128-slot heap, because the
    // per-layer brackets need 2*num_layers+1 consecutive slots starting at 1 and the
    // layer-0 op stamps live at 41..57. Past 20 layers the two would overlap, so a
    // big model keeps the op decomposition and drops the per-layer halves.
    const bool layer_ts = trace_pipe && s.ts_heap && s.ts_read && num_layers <= 20;
    const bool op_ts = op_stamps && s.ts_heap && s.ts_read;
    // End of the whole submission for the op-stamp table when the layer brackets are
    // off (slot 2*num_layers+1 is not ours to use then). 63 is clear of every other
    // diagnostic slot.
    const UINT op_end_slot = 63;
    if (layer_ts || op_ts) {
        s.list->EndQuery(s.ts_heap.Get(), D3D12_QUERY_TYPE_TIMESTAMP, 0);
    }
    // Everything recorded from here to kTokenEnd is what the token bracket times, so the
    // byte counter starts empty at the same instant the window opens.
    s.sub_bytes = 0;
    if (s.trace) {
        s.list->EndQuery(s.ts_heap.Get(), D3D12_QUERY_TYPE_TIMESTAMP, ts::kTokenStart);
    }
    const UINT op_stamp_first = 41; // layer-0 op stamps live at 41..57

    // datt is the only scratch buffer that alternates state every layer (attention
    // writes it as a UAV, o-gemv reads it as an SRV). Routing it back through COMMON
    // between layers made the driver drain the GPU once per layer: with
    // ZEN_D3D12_OPSTAMPS=1 the stall measured 77-96us at the attention entry on an
    // RX 9070 XT, worth ~1.35ms per 16-layer token, and it moved between the datt
    // transition and the attention dispatch from run to run (drain signature, not
    // work). Keep it in a live state for the whole token and take the single
    // COMMON->UAV step here, where it costs once instead of once per layer.
    transition(s, s.datt.Get(), D3D12_RESOURCE_STATE_COMMON,
               D3D12_RESOURCE_STATE_UNORDERED_ACCESS);

    for (std::size_t li = 0; li < num_layers; ++li) {
        const auto& p = layers[li];
        const auto& w = lw[li];
        const std::size_t layer_idx = p.layer;
        const std::size_t pos = p.pos;
        const std::size_t first_pos = p.first_pos;
        const std::size_t pairs = p.pairs;
        const std::size_t stride = s.kv_heads * s.kv_context * s.kv_head_dim * sizeof(float);
        const std::size_t dst = layer_idx * stride + pos * kv_bytes;
        // Direct append binding offset: root UAV addresses must be 256B aligned. Real
        // model shapes always are (kv row = kv_heads*head_dim*4 >= 256B); tiny
        // test shapes may not be, and those keep the copy path.
        const bool row_aligned = (dst % 256 == 0);
        const bool k_direct = kv_direct && row_aligned;
        const std::uint32_t kv_base =
            static_cast<std::uint32_t>(layer_idx * kv_heads * s.kv_context * head_dim);
        const float inv_scale = 1.0f / std::sqrt(static_cast<float>(head_dim));

        // All layers share one command list. Recording them into separate lists
        // put the resource transitions on a different (already closed) list, so
        // the submitted work ran with undefined resource states and its output
        // depended on leftover GPU state. One list keeps every barrier with the
        // work it orders, and still costs a single submission.
        ID3D12GraphicsCommandList* list = s.list.Get();

        // Per-layer parameter offsets (use same base, different slots)
        const std::uint64_t kGemvBase = 4096;
        const std::uint64_t kRms1 = 5888;
        const std::uint64_t kRms2 = 6144;
        const std::uint64_t kAdd1 = 6400;
        const std::uint64_t kAdd2 = 6656;
        const std::uint64_t kSilu = 6912;
        const std::uint64_t kRopeParamOffset = 1024;
        const std::uint64_t kRopeParamOffset2 = 1536;
        // Fused LM-head param slots, past every per-layer slot in the param buffer.
        // Used by the per-layer write loop below and the LM-head recording after it.
        const std::uint64_t kGemvLm = 7168;
        const std::uint64_t kRmsLm = 7424;
        // q/k norm slots: layer-invariant (row length, rows, epsilon are model
        // constants), so one pair of slots serves every layer.
        const std::uint64_t kQkNormQ = 7680;
        const std::uint64_t kQkNormK = 7936;
        // The attention cbuffer is the ONLY per-layer-varying parameter set in this
        // loop (kv_base/v_base). Every other slot carries layer-invariant values, so
        // the record-time CPU overwrites are idempotent; a shared attention slot is
        // not, because the GPU reads upload-heap CBVs at execution time - every layer
        // would attend to the LAST layer's cache slice and decode emits garbage from
        // the first token. Each layer therefore records and binds its own 256B-aligned
        // slot past the legacy region (the file-scope kAttnParamOffset at 1280 stays
        // for the one-layer-per-submission paths, which cannot alias).
        const std::uint64_t kAttnParamSlot = 8192 + li * 256;

        // The fused q|k|v table writes one contiguous output, so it cannot target the
        // vcache row directly; KVDIRECT takes the three separate matvecs (two extra
        // tiny dispatches against a ~190us/layer copy-visibility win).
        const bool use_fqkv = fuse_qkv_all && !kv_direct;
        if (use_fqkv) {
            write_gemv(kGemvBase + 0, q_width + 2 * kv_width, hidden);
        } else {
            write_gemv(kGemvBase + 0, q_width, hidden);
            write_gemv(kGemvBase + 256, kv_width, hidden);
            write_gemv(kGemvBase + 512, kv_width, hidden);
        }
        write_gemv(kGemvBase + 768, hidden, q_width);
        if (fuse_gu_all) {
            write_gemv(kGemvBase + 1024, 2 * ffn_rows, hidden);
        } else {
            write_gemv(kGemvBase + 1024, ffn_rows, hidden);
            write_gemv(kGemvBase + 1280, ffn_rows, hidden);
        }
        write_gemv(kGemvBase + 1536, hidden, ffn_rows);
        write_rms(kRms1);
        write_rms(kRms2);
        write_addn(kAdd1);
        write_addn(kAdd2);
        write_silu(kSilu);
        // The rope cbuffers (1024/1536) are shared across layers and are only safe
        // because heads/head_dim/pairs/pad0 are model-constant - identical for every
        // layer, so the record-time overwrites are idempotent. If a model ever varies
        // the rotary config per layer, these slots need the same per-layer treatment
        // as the attention cbuffer below.
        write_rope(kRopeParamOffset, heads, head_dim, pairs, layers[li].rope_pairs_adjacent != 0);
        write_rope(kRopeParamOffset2, kv_heads, head_dim, pairs, layers[li].rope_pairs_adjacent != 0);
        write_attn(kAttnParamSlot, heads, kv_heads, head_dim, s.kv_context, first_pos, pos, inv_scale, 0, scores_floats, kv_base);
        if (lm_active) {
            write_gemv(kGemvLm, lm->vocab_rows, hidden);
            auto* lmrp = reinterpret_cast<RmsParams*>(static_cast<std::uint8_t*>(s.params_cpu) + kRmsLm);
            lmrp->count = static_cast<std::uint32_t>(hidden);
            lmrp->rows = 1;
            lmrp->epsilon = lm->epsilon;
            lmrp->pad = 0;
        }

        // Copy this layer's input (host-provided x for layer 0, the previous
        // layer's residual output otherwise) into the default-heap staging. For
        // layer 0 the source is an upload-heap buffer: buffers in COMMON/GENERIC_READ
        // may be read by copy commands without transitions. From layer 1 on the
        // source is s.ybuf's a_fin region, which sits in UAV after the previous
        // layer's residual add; a pair of transitions makes it a COPY_SOURCE.
        if (layer_ts || (op_ts && li == 0)) {
            s.list->EndQuery(s.ts_heap.Get(), D3D12_QUERY_TYPE_TIMESTAMP,
                             ts::kLayerBracketFirst + 2 * li);
        }
        transition_on(list, s.hin.Get(), D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
                      D3D12_RESOURCE_STATE_COPY_DEST);
        if (li == 0) {
            list->CopyBufferRegion(s.hin.Get(), 0, s.xbuf.Get(), 0, hidden_bytes);
        } else {
            transition(s, s.ybuf.Get(), D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                       D3D12_RESOURCE_STATE_COPY_SOURCE);
            list->CopyBufferRegion(s.hin.Get(), 0, s.ybuf.Get(), a_fin, hidden_bytes);
            transition(s, s.ybuf.Get(), D3D12_RESOURCE_STATE_COPY_SOURCE,
                       D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
        }
        transition_on(list, s.hin.Get(), D3D12_RESOURCE_STATE_COPY_DEST,
                      D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);

        const std::uint64_t pb = s.params->GetGPUVirtualAddress();
        const std::uint64_t a_base = s.ybuf->GetGPUVirtualAddress();
        const std::uint64_t b_base = s.fbuf->GetGPUVirtualAddress();
        const std::uint64_t c_base = s.hbuf->GetGPUVirtualAddress();
        const std::uint64_t hin_gva = s.hin->GetGPUVirtualAddress();
        const std::uint64_t nrm_gva = s.nrm->GetGPUVirtualAddress() + (2 * li) * hidden_bytes;
        const std::uint64_t nrm2_gva = s.nrm->GetGPUVirtualAddress() + (2 * li + 1) * hidden_bytes;

        auto groups = [](std::size_t rows) { return static_cast<UINT>((rows + kRowsPerGroup - 1) / kRowsPerGroup); };

        // Layer-0 op boundary stamping: the previous stamp is each op's start,
        // the next stamp its end, so consecutive deltas are per-op GPU times.
        auto stamp_op = [&](UINT delta) {
            if (op_stamps && li == 0 && s.ts_heap && s.ts_read) {
                s.list->EndQuery(s.ts_heap.Get(), D3D12_QUERY_TYPE_TIMESTAMP,
                                 op_stamp_first + delta);
            }
        };

        const bool use_dp4a = dp4a_enabled() && s.pso_gemv_dp4a != nullptr &&
                              s.pso_quantize_acts != nullptr;
        // Producer-fused quantize (ZEN_D3D12_DP4A_FUSEQ=1, needs use_dp4a):
        // the producer dispatches themselves write the qact int8/scale
        // streams, so the 4 standalone quantize dispatches per layer (QKV,
        // O, GU, Down) are skipped. The UAV barrier ordering producer
        // writes before the DP4A GEMV reads is kept at every site. The
        // attention site additionally needs head_dim % 32 == 0 so its
        // 32-blocks align with heads; otherwise only that site falls back
        // to the separate quantize dispatch.
        const bool fuseq_pso = dp4a_fuseq_enabled() && s.pso_rms_fuse != nullptr &&
                               s.pso_silu_fuse != nullptr && s.pso_attn_fuse != nullptr;
        const bool use_fuseq_rms = use_dp4a && fuseq_pso;
        const bool use_fuseq_attn = use_fuseq_rms && (head_dim % kElemsPerBlock) == 0;
        const bool use_fuseq_silu = use_fuseq_rms;
        // DP4A decode: quantise the fp32 input vector into the int8 staging
        // buffer + scale table first (per 32-element block, mirroring
        // quantise_acts_q8_0), then the int8 GEMV consumes both. Inputs live
        // in a_base (a_h / a_h2 / a_f / datt), so in_gva is the source.
        // Each site group writes its own QuantParams slot (kQAct* above): the
        // GPU reads upload-heap CBVs at execution time, so a shared slot would
        // hand every dispatch the last-written cols/blocks. All four slots hold
        // model-constant values, so the per-layer record-time overwrites are
        // idempotent (same discipline as the GemvParams writes above).
        auto write_quant = [&](std::uint64_t slot, std::size_t cols) {
            auto* q = reinterpret_cast<QuantParams*>(
                static_cast<std::uint8_t*>(s.params_cpu) + slot);
            q->blocks = static_cast<std::uint32_t>(cols / kElemsPerBlock);
            q->columns = static_cast<std::uint32_t>(cols);
        };
        // DP4A staging buffer (s.qact, DEFAULT heap, created UAV in the prolog).
        // It lives in its own resource and stays in UNORDERED_ACCESS for the whole
        // submission: both quantize outputs and gemv_dp4a inputs are UAVs (u0/u1
        // and u1/u2 respectively), so a single UAV barrier orders the staging
        // writes before the reads. No state transitions (the old SRV-read dance
        // cost two transitions per site).
        const std::uint64_t qact_base = s.qact->GetGPUVirtualAddress();
        auto qact_to_nsr = [&]() {
            // Kept as a no-op so the call sites below read unchanged: qact is
            // UAV-only now (see above).
            (void)list;
        };
        auto qact_to_uav = [&]() { (void)list; };
        auto quantize = [&](std::uint64_t site_slot, std::uint64_t in_gva,
                            std::size_t cols) {
            write_quant(site_slot, cols);
            list->SetPipelineState(s.pso_quantize_acts.Get());
            // QuantParams: {blocks, columns}
            list->SetComputeRootConstantBufferView(0, pb + site_slot);
            list->SetComputeRootShaderResourceView(1, in_gva);
            list->SetComputeRootUnorderedAccessView(5, qact_base);
            // The scale table is a RWStructuredBuffer (u1), so it goes through
            // the u1 UAV root slot (6), not a t-register SRV slot.
            list->SetComputeRootUnorderedAccessView(6, qact_base + qact_acts_span);
            list->Dispatch(static_cast<UINT>((cols / 32 + 255) / 256), 1, 1);
        };
        auto gemv = [&](std::uint64_t slot, ID3D12Resource* wq, std::uint64_t ws,
                        std::uint64_t in_gva, std::uint64_t out_gva, std::size_t rows) {
            list->SetPipelineState(s.pso_gemv.Get());
            list->SetComputeRootConstantBufferView(0, pb + slot);
            list->SetComputeRootShaderResourceView(1, wq->GetGPUVirtualAddress());
            list->SetComputeRootShaderResourceView(2, ws);
            list->SetComputeRootShaderResourceView(3, in_gva);
            list->SetComputeRootUnorderedAccessView(5, out_gva);
            list->Dispatch(groups(rows), 1, 1);
        };
        auto gemv_dp4a = [&](std::uint64_t slot, ID3D12Resource* wq, std::uint64_t ws,
                             std::size_t cols, std::uint64_t out_gva, std::size_t rows) {
            (void)cols;  // row span comes from the GemvParams at `slot`
            list->SetPipelineState(s.pso_gemv_dp4a.Get());
            list->SetComputeRootConstantBufferView(0, pb + slot);
            list->SetComputeRootShaderResourceView(1, wq->GetGPUVirtualAddress());
            list->SetComputeRootShaderResourceView(2, ws);
            // Staging inputs are UAVs (u1/u2) so qact never leaves
            // UNORDERED_ACCESS; the quantizer's writes are ordered by the UAV
            // barrier at each site.
            list->SetComputeRootUnorderedAccessView(6, qact_base);
            list->SetComputeRootUnorderedAccessView(7, qact_base + qact_acts_span);
            list->SetComputeRootUnorderedAccessView(5, out_gva);
            list->Dispatch(groups(rows), 1, 1);
        };
        // Same call site, either arithmetic: DP4A reads the quantized staging
        // tail (written by the site's hoisted quantize), fp32 reads the raw vector.
        auto gemv_auto = [&](std::uint64_t slot, ID3D12Resource* wq, std::uint64_t ws,
                             std::uint64_t in_gva, std::uint64_t out_gva, std::size_t rows,
                             std::size_t cols) {
            // Q8_0: 34 bytes per 32-element block, i.e. 1.0625 B per weight. Every GEMV in
            // the decode token reads its whole weight matrix once, so this is the streamed
            // byte count -- the numerator the stamped window has to be divided by.
            s.sub_bytes += static_cast<std::uint64_t>(rows) * static_cast<std::uint64_t>(cols) *
                           34 / 32;
            if (use_dp4a) {
                gemv_dp4a(slot, wq, ws, cols, out_gva, rows);
            } else {
                gemv(slot, wq, ws, in_gva, out_gva, rows);
            }
        };

        list->SetComputeRootSignature(s.root.Get());

        stamp_op(0); // rms1 = [41, 42)
        if (use_fuseq_rms) {
            list->SetPipelineState(s.pso_rms_fuse.Get());
            list->SetComputeRootConstantBufferView(0, pb + kRms1);
            list->SetComputeRootShaderResourceView(1, hin_gva);
            list->SetComputeRootShaderResourceView(2, nrm_gva);
            list->SetComputeRootUnorderedAccessView(5, a_base + a_h);
            list->SetComputeRootUnorderedAccessView(8, qact_base);
            list->SetComputeRootUnorderedAccessView(9, qact_base + qact_acts_span);
            list->Dispatch(1, 1, 1);
        } else {
            list->SetPipelineState(s.pso_rms.Get());
            list->SetComputeRootConstantBufferView(0, pb + kRms1);
            list->SetComputeRootShaderResourceView(1, hin_gva);
            list->SetComputeRootShaderResourceView(2, nrm_gva);
            list->SetComputeRootUnorderedAccessView(5, a_base + a_h);
            list->Dispatch(1, 1, 1);
        }

        // 2-4. Q|K|V matvecs (fused into one dispatch over the concatenated
        // table when available; identical per-row math, so parity holds).
        // KVDIRECT: the v matvec writes its row straight into the vcache slice - the
        // GEMV stores exactly kv_width floats at the bound UAV, which is the cache row
        // layout, so no kernel change is needed and no copy ever runs for v.
        // The Q/K/V matvecs read A.h as an SRV (ybuf goes UAV -> NSR) and write
        // arena B; fbuf itself stays UAV (creation state), so the DP4A quantize
        // writes the staging buffer and the DP4A matvecs read it back without any
        // transition - a UAV barrier is what orders the staging writes, since
        // the staging buffer (s.qact) is disjoint from arena B (qact_* prolog).
        transition(s, s.ybuf.Get(), D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
        stamp_op(1); // q = [42, 43)
        if (use_dp4a) {
            // One quantize for the shared Q/K/V input (fused and unfused read the
            // same vector); the matvecs below consume the staging buffer. The
            // staging buffer lives in s.qact (its own UAV-only resource), read
            // back as UAVs (u1/u2) - only the barrier orders the writes. When
            // the producer fused (use_fuseq_rms), rms1 already wrote both
            // streams, so only the ordering barrier remains.
            if (!use_fuseq_rms) {
                quantize(kQActQkv, a_base + a_h, hidden);
            }
            uav_barrier_on(list, s.qact.Get());
            qact_to_nsr();
        }
        if (use_fqkv) {
            gemv_auto(kGemvBase + 0, fqkv[li]->quants.Get(), fqkv[li]->scales_va,
                      a_base + a_h, b_base + b_q, q_width + 2 * kv_width, hidden);
            // One dispatch covers q, k and v, so there is no boundary between them. Stamp
            // both closers here rather than leaving slots 43/44 unwritten: unwritten slots
            // keep the previous token's values, which is how a fused run reported a k/v
            // split of 1.7/0.2 us (0.2 us for 1.11 MB is 5.5 TB/s, i.e. no GEMV at all).
            // Zero-length rows are printed as n/a by the layer-0 table.
            stamp_op(2);
            stamp_op(3);
        } else {
            gemv_auto(kGemvBase + 0, w.qq.Get(), w.qs, a_base + a_h, b_base + b_q, q_width, hidden);
            stamp_op(2); // k = [43, 44)
            gemv_auto(kGemvBase + 256, w.kq.Get(), w.ks, a_base + a_h, b_base + b_k, kv_width, hidden);
            stamp_op(3); // v = [44, 45)
            gemv_auto(kGemvBase + 512, w.vq.Get(), w.vs, a_base + a_h,
                      k_direct ? (s.vcache->GetGPUVirtualAddress() + dst) : (b_base + b_v), kv_width,
                      hidden);
        }
        if (use_dp4a) {
            qact_to_uav();  // restore the staging write state for the next site
        }

        // 4b. Per-head q/k RMS normalisation (Qwen3: attn_q_norm / attn_k_norm),
        // between the matvecs and RoPE exactly as the CPU path orders it. The kernel
        // normalises in place, so it reads and rewrites the rows the matvecs just
        // produced: no third arena buffer, and fbuf is already UNORDERED_ACCESS here,
        // so this costs two dispatches and two GPU-scoped UAV barriers instead of four
        // state transitions. In place is safe by construction - each element is read
        // and then written by the one thread that owns it - and both views of the
        // buffer are UAV roots, which is the only way to alias them under D3D12's
        // one-state-per-resource rule.
        if (qk_enabled) {
            uav_barrier(s, s.fbuf.Get());  // Q/K matvec outputs before the norm reads
            const std::uint64_t qk_va = s.nrm->GetGPUVirtualAddress() + qk_base;
            list->SetPipelineState(s.pso_qknorm.Get());

            write_qk(kQkNormQ, head_dim, heads);
            list->SetComputeRootConstantBufferView(0, pb + kQkNormQ);
            list->SetComputeRootShaderResourceView(1, qk_va + (2 * li) * qk_stride);
            list->SetComputeRootUnorderedAccessView(6, b_base + b_q);
            list->SetComputeRootUnorderedAccessView(5, b_base + b_q);
            list->Dispatch(static_cast<UINT>(heads), 1, 1);

            write_qk(kQkNormK, head_dim, kv_heads);
            list->SetComputeRootConstantBufferView(0, pb + kQkNormK);
            list->SetComputeRootShaderResourceView(1, qk_va + (2 * li + 1) * qk_stride);
            list->SetComputeRootUnorderedAccessView(6, b_base + b_k);
            list->SetComputeRootUnorderedAccessView(5, b_base + b_k);
            list->Dispatch(static_cast<UINT>(kv_heads), 1, 1);

            uav_barrier(s, s.fbuf.Get());  // normalised rows before rope reads them
        }

        // 5/6. RoPE on q and k. Rope-k writes its output straight into the kcache row
        // when the append is direct: the kernel stores heads*head_dim (= kv_width)
        // floats at the bound UAV, which is exactly the [context][kv_heads][head_dim]
        // row layout, so the same instruction stream that used to feed the
        // CopyBufferRegion now populates the cache with no intermediate stop.
        transition(s, s.fbuf.Get(), D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
        transition(s, s.ybuf.Get(), D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
        stamp_op(4); // rope-q = [45, 46)
        list->SetPipelineState(s.pso_rope.Get());
        list->SetComputeRootConstantBufferView(0, pb + kRopeParamOffset);
        list->SetComputeRootShaderResourceView(1, b_base + b_q);
        list->SetComputeRootShaderResourceView(2, s.dcos->GetGPUVirtualAddress() + li * tab_stride);
        list->SetComputeRootShaderResourceView(3, s.dsin->GetGPUVirtualAddress() + li * tab_stride);
        list->SetComputeRootUnorderedAccessView(5, a_base + a_qr);
        list->Dispatch(static_cast<UINT>((q_width + 255) / 256), 1, 1);

        list->SetComputeRootConstantBufferView(0, pb + kRopeParamOffset2);
        list->SetComputeRootShaderResourceView(1, b_base + b_k);
        list->SetComputeRootUnorderedAccessView(
            5, k_direct ? (s.kcache->GetGPUVirtualAddress() + dst) : (a_base + a_kr));
        stamp_op(5); // rope-k = [46, 47)
        list->Dispatch(static_cast<UINT>((kv_width + 255) / 256), 1, 1);

        // 7. Append k and v.
        // KVDIRECT: k and v were written by the dispatches above, so there is nothing
        // to copy and the caches never leave UNORDERED_ACCESS. One UAV barrier orders
        // those writes with the attention reads below (and the next layer's writes).
        // Legacy path: two CopyBufferRegions cycling the caches through COPY_DEST, plus
        // the copy-source round trips on the arenas they read from.
        D3D12_RESOURCE_STATES fbuf_after_append = D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE;
        stamp_op(6); // cache = [47, 48)
        if (k_direct) {
            // In-stream probes kept at their historic slot positions so trace tooling
            // stays comparable; probe0 (xbuf->yread, zero transitions) remains the
            // no-transition copy baseline.
            if (op_stamps && li == 0 && s.ts_heap && s.ts_read) {
                s.list->EndQuery(s.ts_heap.Get(), D3D12_QUERY_TYPE_TIMESTAMP, 34);
                s.list->CopyBufferRegion(s.yread.Get(), 0, s.xbuf.Get(), 0, 2048);
                s.list->EndQuery(s.ts_heap.Get(), D3D12_QUERY_TYPE_TIMESTAMP, 35);
            }
            // Straddle the barrier: slots 61/62 isolate its own GPU cost from the
            // QKV/rope drain it waits on (58/59/60 keep their historic meaning).
            if (op_stamps && li == 0 && s.ts_heap && s.ts_read) {
                s.list->EndQuery(s.ts_heap.Get(), D3D12_QUERY_TYPE_TIMESTAMP, 61);
            }
            uav_barrier(s, nullptr);
            if (op_stamps && li == 0 && s.ts_heap && s.ts_read) {
                s.list->EndQuery(s.ts_heap.Get(), D3D12_QUERY_TYPE_TIMESTAMP, 62);
            }
            if (op_stamps && li == 0 && s.ts_heap && s.ts_read) {
                s.list->EndQuery(s.ts_heap.Get(), D3D12_QUERY_TYPE_TIMESTAMP, 58);
                s.list->EndQuery(s.ts_heap.Get(), D3D12_QUERY_TYPE_TIMESTAMP, 59);
                s.list->EndQuery(s.ts_heap.Get(), D3D12_QUERY_TYPE_TIMESTAMP, 60);
            }
        } else {
            fbuf_after_append = D3D12_RESOURCE_STATE_COPY_SOURCE;
            transition(s, s.ybuf.Get(), D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COPY_SOURCE);
            transition(s, s.fbuf.Get(), D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE, D3D12_RESOURCE_STATE_COPY_SOURCE);
            transition_on(list, s.kcache.Get(), D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COPY_DEST);
            transition_on(list, s.vcache.Get(), D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COPY_DEST);
            // In-stream probes: probe0 (xbuf->yread, zero transitions) is a
            // no-transition copy baseline; the two per-copy stamps split the two
            // cache appends so the big-destination cost can be attributed per copy.
            if (op_stamps && li == 0 && s.ts_heap && s.ts_read) {
                s.list->EndQuery(s.ts_heap.Get(), D3D12_QUERY_TYPE_TIMESTAMP, 34);
                s.list->CopyBufferRegion(s.yread.Get(), 0, s.xbuf.Get(), 0, 2048);
                s.list->EndQuery(s.ts_heap.Get(), D3D12_QUERY_TYPE_TIMESTAMP, 35);
            }
            list->CopyBufferRegion(s.kcache.Get(), dst, s.ybuf.Get(), a_kr, kv_bytes);
            if (op_stamps && li == 0 && s.ts_heap && s.ts_read) {
                s.list->EndQuery(s.ts_heap.Get(), D3D12_QUERY_TYPE_TIMESTAMP, 58);
            }
            list->CopyBufferRegion(s.vcache.Get(), dst, s.fbuf.Get(), b_v, kv_bytes);
            if (op_stamps && li == 0 && s.ts_heap && s.ts_read) {
                s.list->EndQuery(s.ts_heap.Get(), D3D12_QUERY_TYPE_TIMESTAMP, 59);
            }
            transition_on(list, s.kcache.Get(), D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
            transition_on(list, s.vcache.Get(), D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
            transition(s, s.ybuf.Get(), D3D12_RESOURCE_STATE_COPY_SOURCE, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
            if (op_stamps && li == 0 && s.ts_heap && s.ts_read) {
                s.list->EndQuery(s.ts_heap.Get(), D3D12_QUERY_TYPE_TIMESTAMP, 60);
            }
        }

        // Diagnostic split of the pre-attention transitions (slots 36/37/38): the
        // layer-0 cache bucket spans everything up to the attn stamp, and these two
        // barriers were the only unmeasured work inside it.
        if (op_stamps && li == 0 && s.ts_heap && s.ts_read) {
            s.list->EndQuery(s.ts_heap.Get(), D3D12_QUERY_TYPE_TIMESTAMP, 36);
        }
        if (op_stamps && li == 0 && s.ts_heap && s.ts_read) {
            s.list->EndQuery(s.ts_heap.Get(), D3D12_QUERY_TYPE_TIMESTAMP, 39);
        }

        // 8. Attention over the whole visible window. The caches are bound as UAVs at
        // the buffer base (always 256B aligned); the layer slice offset rides in the
        // attention cbuffer (kv_base/v_base).
        if (k_direct) {
            // rope-q wrote a_qr through the u0 slot, so ybuf is in UAV; the attention
            // kernel reads it as an SRV.
            transition(s, s.ybuf.Get(), D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
        }
        if (op_stamps && li == 0 && s.ts_heap && s.ts_read) {
            s.list->EndQuery(s.ts_heap.Get(), D3D12_QUERY_TYPE_TIMESTAMP, 37);
        }
        // (datt stays in UNORDERED_ACCESS across layers: the previous layer's
        // o-gemv handed it back in UAV, so the attention dispatch needs no barrier.)
        if (op_stamps && li == 0 && s.ts_heap && s.ts_read) {
            s.list->EndQuery(s.ts_heap.Get(), D3D12_QUERY_TYPE_TIMESTAMP, 38);
        }
        if (op_stamps && li == 0 && s.ts_heap && s.ts_read) {
            s.list->EndQuery(s.ts_heap.Get(), D3D12_QUERY_TYPE_TIMESTAMP, 40);
            s.list->EndQuery(s.ts_heap.Get(), D3D12_QUERY_TYPE_TIMESTAMP, 70);
        }
        stamp_op(7); // attn = [48, 49)
        if (use_fuseq_attn) {
            list->SetPipelineState(s.pso_attn_fuse.Get());
            list->SetComputeRootConstantBufferView(0, pb + kAttnParamSlot);
            list->SetComputeRootShaderResourceView(1, a_base + a_qr);
            list->SetComputeRootUnorderedAccessView(6, s.kcache->GetGPUVirtualAddress());
            list->SetComputeRootUnorderedAccessView(7, s.vcache->GetGPUVirtualAddress());
            list->SetComputeRootUnorderedAccessView(5, s.datt->GetGPUVirtualAddress());
            list->SetComputeRootUnorderedAccessView(8, qact_base);
            list->SetComputeRootUnorderedAccessView(9, qact_base + qact_acts_span);
            list->Dispatch(static_cast<UINT>(heads), 1, 1);
        } else {
            // attention3 (a3): one 256-thread workgroup per head, the KV window split
            // across its waves - the default decode kernel. attention2 (a2): two
            // heads per 64-thread group. attention.hlsl: one 32-lane group per head.
            // The fuseq variant above has its own 1-head grid and is untouched:
            // it only runs under ZEN_D3D12_DP4A=1, out of scope for this gate.
            const bool a3 = use_attn3(s);
            const bool a2 = !a3 && use_attn2(s, pos);
            list->SetPipelineState(a3 ? s.pso_attn3.Get()
                                      : (a2 ? s.pso_attn2.Get() : s.pso_attn.Get()));
            list->SetComputeRootConstantBufferView(0, pb + kAttnParamSlot);
            list->SetComputeRootShaderResourceView(1, a_base + a_qr);
            list->SetComputeRootUnorderedAccessView(6, s.kcache->GetGPUVirtualAddress());
            list->SetComputeRootUnorderedAccessView(7, s.vcache->GetGPUVirtualAddress());
            list->SetComputeRootUnorderedAccessView(5, s.datt->GetGPUVirtualAddress());
            // attention3 keeps the historical one-workgroup-per-head grid; the
            // split across the KV window lives inside the workgroup.
            list->Dispatch((a2 && !a3) ? static_cast<UINT>((heads + 1) / 2)
                                       : static_cast<UINT>(heads), 1, 1);
        }
        if (op_stamps && li == 0 && s.ts_heap && s.ts_read) {
            s.list->EndQuery(s.ts_heap.Get(), D3D12_QUERY_TYPE_TIMESTAMP, 71);
        }
        if (kv_direct) {
            // Order this layer's cache reads before the next layer's cache writes
            // (WAR hazard on the shared cache buffers).
            if (op_stamps && li == 0 && s.ts_heap && s.ts_read) {
                s.list->EndQuery(s.ts_heap.Get(), D3D12_QUERY_TYPE_TIMESTAMP, 72);
            }
            uav_barrier(s, nullptr);
            if (op_stamps && li == 0 && s.ts_heap && s.ts_read) {
                s.list->EndQuery(s.ts_heap.Get(), D3D12_QUERY_TYPE_TIMESTAMP, 73);
            }
        }

        // 9. attn_output matvec
        transition(s, s.datt.Get(), D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
        transition(s, s.ybuf.Get(), D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
        stamp_op(8); // o-gemv = [49, 50)
        if (use_dp4a) {
            // The staging buffer is a separate resource, so the o site needs no
            // fbuf transition dance at all: quantize (UAV write) -> UAV barrier
            // -> UAV->NSR -> DP4A matvec (SRV read of the tail, UAV write of
            // arena A) -> NSR->UAV, and the append state of fbuf is untouched.
            // When attention fused the quantize (use_fuseq_attn), only the
            // ordering barrier before the DP4A matvec remains.
            if (!use_fuseq_attn) {
                quantize(kQActO, s.datt->GetGPUVirtualAddress() + scores_floats * sizeof(float), q_width);
            }
            uav_barrier_on(list, s.qact.Get());
            qact_to_nsr();
            gemv_dp4a(kGemvBase + 768, w.oq.Get(), w.os_, q_width, a_base + a_t0, hidden);
            qact_to_uav();
        } else {
            gemv(kGemvBase + 768, w.oq.Get(), w.os_, s.datt->GetGPUVirtualAddress() + scores_floats * sizeof(float), a_base + a_t0, hidden);
        }
        // Hand datt back to the next layer's attention without a COMMON round trip.
        transition(s, s.datt.Get(), D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);

        // 10. C.h1 = A.t0 + x
        if (layer_ts) {
            s.list->EndQuery(s.ts_heap.Get(), D3D12_QUERY_TYPE_TIMESTAMP, 2 + 2 * li);
        }
        transition(s, s.ybuf.Get(), D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
        stamp_op(9); // addn1 = [50, 51)
        list->SetPipelineState(s.pso_addn.Get());
        list->SetComputeRootConstantBufferView(0, pb + kAdd1);
        list->SetComputeRootShaderResourceView(1, a_base + a_t0);
        list->SetComputeRootShaderResourceView(2, hin_gva);
        list->SetComputeRootUnorderedAccessView(5, c_base);
        list->Dispatch(static_cast<UINT>((hidden + 255) / 256), 1, 1);

        // 11. A.h2 = rmsnorm(C.h1, ffn_norm)
        transition(s, s.hbuf.Get(), D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
        transition(s, s.ybuf.Get(), D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
        stamp_op(10); // rms2 = [51, 52)
        if (use_fuseq_rms) {
            list->SetPipelineState(s.pso_rms_fuse.Get());
            list->SetComputeRootConstantBufferView(0, pb + kRms2);
            list->SetComputeRootShaderResourceView(1, c_base);
            list->SetComputeRootShaderResourceView(2, nrm2_gva);
            list->SetComputeRootUnorderedAccessView(5, a_base + a_h2);
            list->SetComputeRootUnorderedAccessView(8, qact_base);
            list->SetComputeRootUnorderedAccessView(9, qact_base + qact_acts_span);
            list->Dispatch(1, 1, 1);
        } else {
            list->SetPipelineState(s.pso_rms.Get());
            list->SetComputeRootConstantBufferView(0, pb + kRms2);
            list->SetComputeRootShaderResourceView(1, c_base);
            list->SetComputeRootShaderResourceView(2, nrm2_gva);
            list->SetComputeRootUnorderedAccessView(5, a_base + a_h2);
            list->Dispatch(1, 1, 1);
        }

        // 12/13. gate|up from A.h2 into B
        transition(s, s.ybuf.Get(), D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
        transition(s, s.fbuf.Get(), fbuf_after_append, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
        stamp_op(11); // gate = [52, 53)
        if (use_dp4a) {
            // Both gate and up read A.h2 (fused or not), so one quantize serves
            // both matvecs; the staging buffer (s.qact) is UAV on entry (the
            // previous site's closing transition restored it). When rms2 fused
            // the quantize (use_fuseq_rms), only the ordering barrier remains.
            if (!use_fuseq_rms) {
                quantize(kQActGu, a_base + a_h2, hidden);
            }
            uav_barrier_on(list, s.qact.Get());
            qact_to_nsr();
        }
        if (fuse_gu_all) {
            gemv_auto(kGemvBase + 1024, fgu[li]->quants.Get(), fgu[li]->scales_va,
                      a_base + a_h2, b_base + b_g, 2 * ffn_rows, hidden);
        } else {
            gemv_auto(kGemvBase + 1024, w.gq.Get(), w.gs, a_base + a_h2, b_base + b_g, ffn_rows, hidden);
            stamp_op(12); // up = [53, 54)
            gemv_auto(kGemvBase + 1280, w.uq.Get(), w.us, a_base + a_h2, b_base + b_u, ffn_rows, hidden);
        }
        if (use_dp4a) {
            qact_to_uav();  // restore the staging write state for the next site
        }

        // 14. A.f = silu(B.g) * B.u
        transition(s, s.fbuf.Get(), D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
        transition(s, s.ybuf.Get(), D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
        stamp_op(13); // silu = [54, 55)
        if (use_fuseq_silu) {
            list->SetPipelineState(s.pso_silu_fuse.Get());
            list->SetComputeRootConstantBufferView(0, pb + kSilu);
            list->SetComputeRootShaderResourceView(1, b_base + b_g);
            list->SetComputeRootShaderResourceView(2, b_base + b_u);
            list->SetComputeRootUnorderedAccessView(5, a_base + a_f);
            list->SetComputeRootUnorderedAccessView(8, qact_base);
            list->SetComputeRootUnorderedAccessView(9, qact_base + qact_acts_span);
            list->Dispatch(static_cast<UINT>((ffn_rows / 32 + 255) / 256), 1, 1);
        } else {
            list->SetPipelineState(s.pso_silu.Get());
            list->SetComputeRootConstantBufferView(0, pb + kSilu);
            list->SetComputeRootShaderResourceView(1, b_base + b_g);
            list->SetComputeRootShaderResourceView(2, b_base + b_u);
            list->SetComputeRootUnorderedAccessView(5, a_base + a_f);
            list->Dispatch(static_cast<UINT>((ffn_rows + 255) / 256), 1, 1);
        }

        // 15. B.d = down @ A.f
        transition(s, s.ybuf.Get(), D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
        transition(s, s.fbuf.Get(), D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
        stamp_op(14); // down = [55, 56)
        if (use_dp4a) {
            if (!use_fuseq_silu) {
                quantize(kQActDown, a_base + a_f, ffn_rows);
            }
            uav_barrier_on(list, s.qact.Get());
            qact_to_nsr();
        }
        gemv_auto(kGemvBase + 1536, w.dq_.Get(), w.ds, a_base + a_f, b_base + b_d, hidden, ffn_rows);
        if (use_dp4a) {
            qact_to_uav();  // restore the staging write state for the next layer
        }

        // 16. A.fin = C.h1 + B.d
        transition(s, s.fbuf.Get(), D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
        transition(s, s.ybuf.Get(), D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
        stamp_op(15); // addn2 = [56, 57)
        list->SetPipelineState(s.pso_addn.Get());
        list->SetComputeRootConstantBufferView(0, pb + kAdd2);
        list->SetComputeRootShaderResourceView(1, c_base);
        list->SetComputeRootShaderResourceView(2, b_base + b_d);
        list->SetComputeRootUnorderedAccessView(5, a_base + a_fin);
        list->Dispatch(static_cast<UINT>((hidden + 255) / 256), 1, 1);
        stamp_op(16); // end of layer 0 = [57]

        // Final layer: read back to host. Other layers: nothing - the next
        // layer's input copy (to s.hin) reads the result directly out of s.ybuf,
        // so no per-layer output copy exists any more.
        if (li == num_layers - 1) {
            transition(s, s.ybuf.Get(), D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COPY_SOURCE);
            list->CopyBufferRegion(s.yread.Get(), 0, s.ybuf.Get(), a_fin, hidden_bytes);
            transition(s, s.ybuf.Get(), D3D12_RESOURCE_STATE_COPY_SOURCE, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
        }

        // Restore buffers to expected states for next layer
        transition(s, s.fbuf.Get(), D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
        transition(s, s.hbuf.Get(), D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);

    }

    // Fused LM head (same command list): final rmsnorm over the last residual, vocab
    // GEMV, logits readback. Numerics match rms_norm + gemv_q8_0 exactly: same
    // rmsnorm/GEMV kernels and parameter shapes, the norm table comes from the same
    // upload, the head weights from the same repacked residency, epsilon from the
    // caller. ybuf ends the layer loop in UNORDERED_ACCESS (a_fin written by addn2);
    // datt is left in UAV by the last layer's o-gemv.
    // Parameter slots sit past every per-layer slot (7168/7424 < 8192); the per-layer
    // attention slots start at 8192.
    constexpr std::uint64_t kGemvLm = 7168;
    constexpr std::uint64_t kRmsLm = 7424;
    if (lm_active) {
        const std::uint64_t pb_lm = s.params->GetGPUVirtualAddress();
        const std::uint64_t a_base_lm = s.ybuf->GetGPUVirtualAddress();
        const std::uint64_t lm_norm_off =
            static_cast<std::uint64_t>(2 * num_layers) * hidden_bytes;
        transition(s, s.ybuf.Get(), D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                   D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
        s.list->SetPipelineState(s.pso_rms.Get());
        s.list->SetComputeRootConstantBufferView(0, pb_lm + kRmsLm);
        s.list->SetComputeRootShaderResourceView(1, a_base_lm + a_fin);
        s.list->SetComputeRootShaderResourceView(2, s.nrm->GetGPUVirtualAddress() + lm_norm_off);
        s.list->SetComputeRootUnorderedAccessView(5, s.datt->GetGPUVirtualAddress());
        s.list->Dispatch(1, 1, 1);

        // The GEMV reads the normed activation as an SRV, so datt goes straight from
        // UAV to SRV (no COMMON stop: that cost a GPU drain in the layer loop).
        transition(s, s.datt.Get(), D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                   D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
        transition(s, s.ybuf.Get(), D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
                   D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
        s.list->SetPipelineState(s.pso_gemv.Get());
        s.list->SetComputeRootConstantBufferView(0, pb_lm + kGemvLm);
        s.list->SetComputeRootShaderResourceView(1, lm_entry->quants->GetGPUVirtualAddress());
        s.list->SetComputeRootShaderResourceView(2, lm_entry->scales_va);
        s.list->SetComputeRootShaderResourceView(3, s.datt->GetGPUVirtualAddress());
        s.list->SetComputeRootUnorderedAccessView(5, a_base_lm + logits_off);
        s.list->Dispatch(
            static_cast<UINT>((lm->vocab_rows + kRowsPerGroup - 1) / kRowsPerGroup), 1, 1);

        // Both readbacks ride the same list: hidden state at yread[0..hidden), logits
        // at yread[logits_off..).
        transition(s, s.ybuf.Get(), D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                   D3D12_RESOURCE_STATE_COPY_SOURCE);
        s.list->CopyBufferRegion(s.yread.Get(), logits_off, s.ybuf.Get(), logits_off,
                                 lm->vocab_rows * sizeof(float));
        transition(s, s.ybuf.Get(), D3D12_RESOURCE_STATE_COPY_SOURCE,
                   D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
    }

    // Return datt to COMMON so the next call's prologue barrier is honest. This sits
    // at the tail of the list, where the existing submit-and-wait absorbs the cost.
    transition(s, s.datt.Get(),
               lm_active ? D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE
                         : D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
               D3D12_RESOURCE_STATE_COMMON);

    // Submit the single command list, then wait once for all layers.
    if (layer_ts) {
        s.list->EndQuery(s.ts_heap.Get(), D3D12_QUERY_TYPE_TIMESTAMP,
                         ts::kLayerBracketFirst + 2 * num_layers);
    } else if (op_ts) {
        s.list->EndQuery(s.ts_heap.Get(), D3D12_QUERY_TYPE_TIMESTAMP, op_end_slot);
    }
    if (s.trace) {
        s.list->EndQuery(s.ts_heap.Get(), D3D12_QUERY_TYPE_TIMESTAMP, ts::kTokenEnd);
    }
    if (layer_ts || op_ts) {
        // Resolve the whole heap (128 slots): layer-0 op stamps sit at 41..57, so
        // a count large enough to cover them removes count bookkeeping. Slots
        // that were never stamped resolve as stale values and go unused.
        s.list->ResolveQueryData(s.ts_heap.Get(), D3D12_QUERY_TYPE_TIMESTAMP, 0,
                                 ts::kHeapCount, s.ts_read.Get(), 0);
    }
    if (FAILED(s.list->Close())) return false;
    {
        const auto pipe_start = std::chrono::steady_clock::now();
        ID3D12CommandList* lists[] = {s.list.Get()};
        {
            // Driver acceptance only: this returns once the list is queued, so it
            // separates submission cost from the wait that follows it.
            zen::diag::Scope sub("decode.submit", zen::diag::Phase::host);
            s.queue->ExecuteCommandLists(1, lists);
        }
        ++s.stats.submits;
        s.stats.batches += static_cast<std::uint64_t>(num_layers);
        {
            // Exact per-layer dispatch count: 15 base (rms1, q/k/v, 2x rope,
            // attn, o, addn1, rms2, gate/up, silu, down, addn2), minus 2 for a
            // fused QKV and 1 for a fused gate|up, plus the standalone
            // quantize dispatches DP4A adds that FUSEQ has not removed.
            const bool sub_dp4a = dp4a_enabled() && s.pso_gemv_dp4a != nullptr &&
                                  s.pso_quantize_acts != nullptr;
            const bool sub_rms_silu = sub_dp4a && dp4a_fuseq_enabled() &&
                                      s.pso_rms_fuse != nullptr &&
                                      s.pso_silu_fuse != nullptr &&
                                      s.pso_attn_fuse != nullptr;
            const bool sub_attn = sub_rms_silu && (head_dim % kElemsPerBlock) == 0;
            const std::size_t n_quant = sub_dp4a ? (sub_attn ? 0u : (sub_rms_silu ? 1u : 4u)) : 0u;
            const bool sub_fqkv = fuse_qkv_all && !kv_direct;
            std::size_t per_layer = 15u - (sub_fqkv ? 2u : 0u) - (fuse_gu_all ? 1u : 0u) + n_quant;
            s.stats.dispatches += static_cast<std::uint64_t>(num_layers * per_layer);
        }
        if (lm_active) {
            s.stats.dispatches += 2;  // final rmsnorm + vocab GEMV
        }

        {
            // The fence wait proper. Everything the GPU spends is inside this span, so
            // wall minus (submit + fence) is host time, and fence minus device-busy is
            // launch latency the token cannot hide.
            zen::diag::Scope fw("decode.fence", zen::diag::Phase::host);
            if (!wait_gpu(s)) return false;
        }
        // This path waits directly instead of through execute_and_wait(), so
        // without this the whole multi-layer submission is missing from the
        // wait/fence accounting and the trace report understates decode.
        const std::uint64_t pipe_us = static_cast<std::uint64_t>(
            std::chrono::duration_cast<std::chrono::microseconds>(
                std::chrono::steady_clock::now() - pipe_start).count());
        s.stats.wait_us += pipe_us;
        s.stats.ffn_wait_us += pipe_us;
        if (const char* trace = std::getenv("ZEN_D3D12_TRACE"); trace && trace[0] == '1') {
            std::printf("[d3d12] pipeline: gpu %.3f ms num_layers=%zu\n", pipe_us / 1000.0, num_layers);
            if (layer_ts || op_ts) {
                std::uint64_t* stamps = nullptr;
                const D3D12_RANGE ts_range{0, sizeof(std::uint64_t) * 128};
                if (SUCCEEDED(s.ts_read->Map(0, &ts_range, reinterpret_cast<void**>(&stamps)))) {
                    if (stamps[ts::kTokenEnd] > stamps[ts::kTokenStart]) {
                        const double token_us =
                            static_cast<double>(stamps[ts::kTokenEnd] - stamps[ts::kTokenStart]) * 1000000.0 /
                            static_cast<double>(s.ts_freq);
                        // Measured bytes, not an assumed 1.31 GB: the counter is what the
                        // queue was actually handed between kTokenStart and kTokenEnd, so
                        // this number answers whether the LM head is inside the window.
                        const double mb = static_cast<double>(s.sub_bytes) / 1e6;
                        const double assigned = 1310.0 / token_us * 1000.0;
                        std::printf("[d3d12] decode token device-busy %.1f us: submitted %.1f MB "
                                    "= %.0f GB/s (assumed 1.31 GB would be %.0f GB/s)\n",
                                    token_us, mb,
                                    token_us > 0.0 ? mb * 1000.0 / token_us : 0.0, assigned);
                    }
                    const auto stamp_us = [freq = s.ts_freq](std::uint64_t a, std::uint64_t b) {
                        return a <= b ? static_cast<double>(b - a) * 1e6 /
                                        static_cast<double>(freq) : 0.0;
                    };
                    const double device_ms =
                        stamp_us(stamps[0], stamps[layer_ts ? 2 * num_layers + 1 : op_end_slot]) /
                        1000.0;
                    if (device_ms >= 0.0) {
                        s.stats.gpu_us += static_cast<std::uint64_t>(device_ms * 1000.0);
                        std::printf("[d3d12] pipeline: device %.3f ms wall %.3f ms overhead %.3f ms\n",
                                    device_ms, pipe_us / 1000.0,
                                    std::max(0.0, pipe_us / 1000.0 - device_ms));
                    // The halves need the per-layer brackets; with only op stamps the
                    // slots past 57 hold no layer boundaries, so the attribution below
                    // would read stale values and report nonsense.
                    if (layer_ts) {
                        double attn_us = 0.0, ffn_us = 0.0;
                        for (std::size_t li = 0; li < num_layers; ++li) {
                            const double a = stamp_us(stamps[1 + 2 * li], stamps[2 + 2 * li]);
                            const double f = li + 1 < num_layers
                                ? stamp_us(stamps[2 + 2 * li], stamps[1 + 2 * (li + 1)])
                                : stamp_us(stamps[2 + 2 * li], stamps[2 * num_layers + 1]);
                            attn_us += a;
                            ffn_us += f;
                            if (layer_stamps) {
                                std::printf("[d3d12] layer %2zu: attn-half %.1f us ffn-half+copy %.1f us\n",
                                            li, a, f);
                            }
                        }
                        std::printf("[d3d12] pipeline: attn-half=%.0f us ffn-half+copy=%.0f us total=%.0f us (walls include inter-layer gaps)\n",
                                    attn_us, ffn_us, attn_us + ffn_us);
                        // Attribute this token's single multi-layer submission to the
                        // components it is actually made of. This path waits directly
                        // instead of through execute_and_wait(), so nothing here used
                        // to reach comp_stats: the whole decode step reported dev=0 and
                        // an idle share of 100%. One submission covers every layer, so
                        // submits is recorded once on the component that owns the list
                        // and the per-layer halves split the device time.
                        note_group(s, Comp::Projections,
                                   static_cast<std::uint64_t>(num_layers),
                                   static_cast<std::uint64_t>(attn_us));
                        note_group(s, Comp::FfnFused,
                                   static_cast<std::uint64_t>(num_layers),
                                   static_cast<std::uint64_t>(ffn_us));
                        {
                            // One fence wait covers both halves, so split it in
                            // proportion to their measured device time; charging it
                            // all to one row would make that row's idle column read
                            // as pure overhead.
                            auto& p = s.comp_stats[static_cast<int>(Comp::Projections)];
                            auto& f = s.comp_stats[static_cast<int>(Comp::FfnFused)];
                            ++p.submits;
                            const double total = attn_us + ffn_us;
                            if (total > 0.0) {
                                p.wait_us += static_cast<std::uint64_t>(
                                    static_cast<double>(pipe_us) * attn_us / total);
                                f.wait_us += static_cast<std::uint64_t>(
                                    static_cast<double>(pipe_us) * ffn_us / total);
                            } else {
                                p.wait_us += pipe_us;
                            }
                        }
                    }
                    if (op_ts && device_ms >= 0.0) {
                        // Layer-0 per-op decomposition: op i spans stamps
                        // (41+i) -> (42+i); copy-in spans layer start (1) -> 41.
                        static const char* const op_names[] = {
                            "copy-in", "rms1", "q-gemv", "k-gemv", "v-gemv",
                            "rope-q", "rope-k", "cache-copy", "attn", "o-gemv",
                            "addn1", "rms2", "gate-gemv", "up-gemv", "silu",
                            "down-gemv", "addn2"};
                        double op_total = 0.0;
                        std::printf("[d3d12] layer0 ops(pos=%zu):", layers[0].pos);
                        for (std::size_t oi = 0; oi < 17; ++oi) {
                            const std::size_t beg = oi == 0 ? 1 : op_stamp_first + oi - 1;
                            const std::size_t end = op_stamp_first + oi;
                            const double t = stamp_us(stamps[beg], stamps[end]);
                            op_total += t;
                            // A zero-length row means the two stamps share an instant: the
                            // boundary does not exist for this shape (k and v inside one
                            // fused QKV dispatch). Printing 0.0 there would read as "this
                            // stage is free" rather than "this stage was never separate".
                            if (t > 0.0) {
                                std::printf(" %s=%.1f", op_names[oi], t);
                            } else {
                                std::printf(" %s=n/a", op_names[oi]);
                            }
                        }
                        // The rows tile [1,57) by construction, so total is the span from the
                        // copy-in start to the addn2 close and edges measures only arithmetic
                        // drift. Do not compare against slots 0/1 here: in this path they are
                        // two adjacent prologue stamps (measured 0.7 us) and not a layer
                        // bracket at all -- reading them as one is how a table comes to
                        // "disagree" with a bracket it never spanned.
                        const double span_us = stamp_us(stamps[1], stamps[op_stamp_first + 16]);
                        std::printf(" | total=%.1f span=%.1f edges=%.1f\n", op_total, span_us,
                                    span_us - op_total);
                        const double probe0 = stamp_us(stamps[34], stamps[35]);
                        const double kcopy = stamp_us(stamps[op_stamp_first + 6], stamps[58]);
                        const double vcopy = stamp_us(stamps[58], stamps[59]);
                        const double cacheback = stamp_us(stamps[59], stamps[60]);
                        const double bar = stamp_us(stamps[61], stamps[62]);
                        const double tail = stamp_us(stamps[60], stamps[36]);
                        const double ybtr = stamp_us(stamps[36], stamps[37]);
                        const double dattr = stamp_us(stamps[37], stamps[38]);
                        std::printf(" | probe0=%.1f kcopy=%.1f vcopy=%.1f cache-transitions=%.1f barrier=%.1f us\n",
                                    probe0, kcopy, vcopy, cacheback, bar);
                        std::printf(" | pre-attn: tail=%.1f ybuf-tr=%.1f datt-tr=%.1f us\n",
                                    tail, ybtr, dattr);
                        std::printf(" | bisect: nop=%.1f pre-pso=%.1f attn-disp=%.1f bar-in=%.1f bar=%.1f\n",
                                    stamp_us(stamps[38], stamps[40]),
                                    stamp_us(stamps[40], stamps[70]),
                                    stamp_us(stamps[70], stamps[71]),
                                    stamp_us(stamps[71], stamps[72]),
                                    stamp_us(stamps[72], stamps[73]));
                        std::printf(" | ops=%.0f us\n", op_total);
                    }
                    }
                    s.ts_read->Unmap(0, &ts_range);
                } else {
                    std::printf("[d3d12] pipeline: ts map failed\n");
                }
            }
        }
        if (const char* st = std::getenv("ZEN_D3D12_STAGE"); st && st[0] == '1') {
            const auto submit_done = std::chrono::steady_clock::now();
            const double bind_us = std::chrono::duration<double, std::micro>(bind_done - bind_start).count();
            const double prep_us = std::chrono::duration<double, std::micro>(record_start - bind_done).count();
            const double rec_us = std::chrono::duration<double, std::micro>(pipe_start - record_start).count();
            std::printf("[pipe] bind=%.0f us prep=%.0f us record=%.0f us gpu=%.0f us\n",
                        bind_us, prep_us, rec_us, double(pipe_us));
        }
    }

    // Read back final output - and the fused logits when the LM head ran in the same
    // submission (hidden state at yread[0..hidden), logits at yread[logits_off..)).
    const std::size_t read_bytes =
        lm_active ? static_cast<std::size_t>(logits_off) + lm->vocab_rows * sizeof(float)
                  : hidden_bytes;
    void* mapped = nullptr;
    const D3D12_RANGE read_range{0, read_bytes};
    {
        // Host-side split of the post-fence tail: Map (which can sync), the logits
        // copy, and the hidden-state copy are measured separately so the readback
        // cost is a reading rather than the remainder of a subtraction.
        zen::diag::Scope rb("decode.readback", zen::diag::Phase::host);
        if (FAILED(s.yread->Map(0, &read_range, &mapped))) return false;
        std::memcpy(output, mapped, hidden_bytes);
        if (lm_active) {
            zen::diag::Scope lc("decode.readback.logits", zen::diag::Phase::host);
            std::memcpy(lm->logits, static_cast<const std::uint8_t*>(mapped) + logits_off,
                        lm->vocab_rows * sizeof(float));
        }
        const D3D12_RANGE written{0, 0};
        s.yread->Unmap(0, &written);
    }
    if (lm_active) {
        lm->fused = true;
    }

    // Every layer wrote this token's k/v rows for position `pos` in the submission that
    // just completed, so the whole [pos, pos + 1) range is now resident. This walks all
    // layers on the host per token, so it is timed rather than left in the remainder.
    {
        zen::diag::Scope kv("decode.kvresidency", zen::diag::Phase::host);
        for (std::size_t li = 0; li < num_layers; ++li) {
            kv_resident_merge(s, layers[li].layer, layers[li].pos, 1);
        }
    }

    if (const char* trace = std::getenv("ZEN_D3D12_TRACE"); trace && trace[0] == '1') {
        std::printf("[d3d12] pipeline: SUCCESS num_layers=%zu%s\n", num_layers,
                    lm_active ? " lm=fused" : "");
    }

    return true;
}
//
// norm -> QKV matvecs -> rope(q) -> rope(k) -> KV append -> GQA attention ->
// attn_output matvec -> residual -> FFN norm -> gate|up -> SiLU -> down -> residual,
// then one readback. q, k and v never leave VRAM, which is what removes the two
// extra submissions (and their ~130us each of fixed fence latency) that the split
// path pays per layer.
//
// Three activation arenas are needed, not two. A dispatch cannot read and write the
// same resource, and the residual base h1 has to stay readable through the whole
// FFN half while both other arenas are being written; with only A and B the final
// residual would need B.h1 and B.d in two different states at once.
//
//   A: h, qr, kr, t0, h2, f, fin      B: q, k, v, g, u, d      C: h1
//
// Every role swap is an explicit full-resource transition, and every buffer is
// returned to the state its owner expects so the next call can assume it.
bool layer_decode(const std::uint8_t* q_w, const std::uint8_t* k_w, const std::uint8_t* v_w,
                  const std::uint8_t* o_w, const std::uint8_t* gate_w, const std::uint8_t* up_w,
                  const std::uint8_t* down_w, const float* attn_norm_w, const float* ffn_norm_w,
                  const float* cos, const float* sin, std::size_t pairs, const float* x,
                  float* out, std::size_t layer, std::size_t pos, std::size_t first_pos,
                  std::size_t hidden, std::size_t heads, std::size_t kv_heads,
                  std::size_t head_dim, std::size_t ffn_rows, float epsilon,
                  bool interleaved_pairs) noexcept {
    State& s = state();
    std::lock_guard<std::mutex> lock(s.mutex);
    if (!init_locked(s)) {
        return false;
    }

    

    const std::size_t q_width = heads * head_dim;
    const std::size_t kv_width = kv_heads * head_dim;
    if (!hidden || !q_width || !kv_width || !ffn_rows || !pairs) {
        ++s.stats.fallbacks;
        return false;
    }
    if (hidden % kElemsPerBlock || ffn_rows % kElemsPerBlock || q_width % kElemsPerBlock ||
        kv_width % kElemsPerBlock) {
        ++s.stats.fallbacks;
        return false;
    }
    if (!s.kcache || layer >= s.kv_layers || pos >= s.kv_context || s.kv_heads != kv_heads ||
        s.kv_head_dim != head_dim) {
        ++s.stats.fallbacks;
        return false;
    }

    // Resolve all seven weights before recording anything, so a residency eviction
    // cannot invalidate a buffer an already-recorded dispatch is reading.
    ComPtr<ID3D12Resource> qq, kq, vq, oq, gq, uq, dq_;
    std::uint64_t qs = 0, ks = 0, vs = 0, os_ = 0, gs = 0, us = 0, ds = 0;
    auto bind = [&](const std::uint8_t* w, std::size_t rows, std::size_t cols,
                    ComPtr<ID3D12Resource>& q, std::uint64_t& sc) {
        WeightEntry* e = lookup_weights(s, w, rows, cols);
        if (!e) {
            return false;
        }
        q = e->quants;
        sc = e->scales_va;
        return true;
    };
    if (!bind(q_w, q_width, hidden, qq, qs) || !bind(k_w, kv_width, hidden, kq, ks) ||
        !bind(v_w, kv_width, hidden, vq, vs) || !bind(o_w, hidden, q_width, oq, os_) ||
        !bind(gate_w, ffn_rows, hidden, gq, gs) || !bind(up_w, ffn_rows, hidden, uq, us) ||
        !bind(down_w, hidden, ffn_rows, dq_, ds)) {
        ++s.stats.fallbacks;
        return false;
    }

    constexpr std::uint64_t kAlign = 256u;
    auto span = [](std::uint64_t bytes) { return (bytes + kAlign - 1) & ~(kAlign - 1); };
    const std::uint64_t hidden_span = span(hidden * sizeof(float));
    const std::uint64_t ffn_span = span(ffn_rows * sizeof(float));
    const std::uint64_t q_span = span(q_width * sizeof(float));
    const std::uint64_t kv_span = span(kv_width * sizeof(float));

    const std::uint64_t a_h = 0;
    const std::uint64_t a_qr = a_h + hidden_span;
    const std::uint64_t a_kr = a_qr + q_span;
    const std::uint64_t a_t0 = a_kr + kv_span;
    const std::uint64_t a_h2 = a_t0 + hidden_span;
    const std::uint64_t a_f = a_h2 + hidden_span;
    const std::uint64_t a_fin = a_f + ffn_span;
    const std::uint64_t a_total = a_fin + hidden_span;

    const std::uint64_t b_q = 0;
    const std::uint64_t b_k = b_q + q_span;
    const std::uint64_t b_v = b_k + kv_span;
    const std::uint64_t b_g = b_v + kv_span;
    const std::uint64_t b_u = b_g + ffn_span;
    const std::uint64_t b_d = b_u + ffn_span;
    const std::uint64_t b_total = b_d + hidden_span;

    // DP4A activation-quant staging layout inside s.qact (its own resource,
    // separate from fbuf - see the State field comment). Offsets match the
    // pipeline's bit for bit, and the buffer only ever grows, so interleaving
    // pipeline/legacy calls under the same mutex never reallocates it away.
    const std::uint64_t qact_max_cols =
        std::max<std::uint64_t>({hidden, ffn_rows, q_width, kv_width});
    const std::uint64_t qact_acts_span = span(qact_max_cols);
    const std::uint64_t qact_scales_span =
        span((qact_max_cols / kElemsPerBlock) * sizeof(float));
    const std::uint64_t qact_total = qact_acts_span + qact_scales_span;

    const std::size_t hidden_bytes = hidden * sizeof(float);
    const std::size_t kv_bytes = kv_width * sizeof(float);
    const std::size_t tab_bytes = pairs * sizeof(float);
    const std::size_t scores_floats = heads * s.kv_context;
    const std::size_t att_floats = heads * head_dim;
    const std::size_t datt_bytes = (scores_floats + att_floats) * sizeof(float);

    if (!reserve_scratch(s, hidden_bytes, a_total)) {
        ++s.stats.fallbacks;
        return false;
    }
    if (!s.fbuf || b_total > s.f_cap) {
        s.fbuf.Reset();
        s.fbuf = create_buffer(s.device.Get(), b_total, D3D12_HEAP_TYPE_DEFAULT,
                               D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                               D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS);
        if (!s.fbuf) {
            s.f_cap = 0;
            ++s.stats.fallbacks;
            return false;
        }
        s.f_cap = static_cast<std::size_t>(b_total);
    }
    if (!s.qact || qact_total > s.qact_cap) {
        s.qact.Reset();
        s.qact = create_buffer(s.device.Get(), qact_total, D3D12_HEAP_TYPE_DEFAULT,
                               D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                               D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS);
        if (!s.qact) {
            s.qact_cap = 0;
            ++s.stats.fallbacks;
            return false;
        }
        s.qact_cap = static_cast<std::size_t>(qact_total);
    }
    if (!s.hbuf || hidden_span > s.h_cap) {
        s.hbuf.Reset();
        s.hbuf = create_buffer(s.device.Get(), hidden_span, D3D12_HEAP_TYPE_DEFAULT,
                               D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                               D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS);
        if (!s.hbuf) {
            s.h_cap = 0;
            ++s.stats.fallbacks;
            return false;
        }
        s.h_cap = static_cast<std::size_t>(hidden_span);
    }
    if (!ensure_upload(s.wbuf, s.w_cpu, s.w_cap, s.device.Get(), hidden_bytes) ||
        !ensure_upload(s.nbuf, s.n_cpu, s.n_cap, s.device.Get(), hidden_bytes)) {
        ++s.stats.fallbacks;
        return false;
    }
    if (!attn_upload(s, s.dcos, s.dcos_cpu, s.dcos_cap, tab_bytes) ||
        !attn_upload(s, s.dsin, s.dsin_cpu, s.dsin_cap, tab_bytes) ||
        !attn_device(s, s.datt, s.datt_cap, datt_bytes)) {
        ++s.stats.fallbacks;
        return false;
    }

    std::memcpy(s.x_cpu, x, hidden_bytes);      // residual base and norm input
    std::memcpy(s.w_cpu, ffn_norm_w, hidden_bytes);
    std::memcpy(s.n_cpu, attn_norm_w, hidden_bytes);
    std::memcpy(s.dcos_cpu, cos, tab_bytes);
    std::memcpy(s.dsin_cpu, sin, tab_bytes);

    auto* base = static_cast<std::uint8_t*>(s.params_cpu);
    constexpr std::uint64_t kGemvBase = 4096;
    constexpr std::uint64_t kRms1 = 5888;
    constexpr std::uint64_t kRms2 = 6144;
    constexpr std::uint64_t kAdd1 = 6400;
    constexpr std::uint64_t kAdd2 = 6656;
    constexpr std::uint64_t kSilu = 6912;
    auto write_gemv = [&](std::uint64_t slot, std::size_t rows, std::size_t cols) {
        auto* p = reinterpret_cast<GemvParams*>(base + slot);
        p->rows = static_cast<std::uint32_t>(rows);
        p->blocks_per_row = static_cast<std::uint32_t>(cols / kElemsPerBlock);
        p->rows_per_group = kRowsPerGroup;
        p->reserved = 0;
    };
    auto write_rms = [&](std::uint64_t slot) {
        auto* p = reinterpret_cast<RmsParams*>(base + slot);
        p->count = static_cast<std::uint32_t>(hidden);
        p->rows = 1;
        p->epsilon = epsilon;
        p->pad = 0;
    };
    auto write_addn = [&](std::uint64_t slot) {
        auto* p = reinterpret_cast<AddnParams*>(base + slot);
        p->count = static_cast<std::uint32_t>(hidden);
        p->pad0 = p->pad1 = p->pad2 = 0;
    };
    write_gemv(kGemvBase + 0, q_width, hidden);
    write_gemv(kGemvBase + 256, kv_width, hidden);
    write_gemv(kGemvBase + 512, kv_width, hidden);
    write_gemv(kGemvBase + 768, hidden, q_width);
    write_gemv(kGemvBase + 1024, ffn_rows, hidden);
    write_gemv(kGemvBase + 1280, ffn_rows, hidden);
    write_gemv(kGemvBase + 1536, hidden, ffn_rows);
    write_rms(kRms1);
    write_rms(kRms2);
    write_addn(kAdd1);
    write_addn(kAdd2);
    auto* silu = reinterpret_cast<SiluParams*>(base + kSilu);
    silu->count = static_cast<std::uint32_t>(ffn_rows);
    silu->pad0 = silu->pad1 = silu->pad2 = 0;
    auto* rp = reinterpret_cast<RopeParams*>(base + kRopeParamOffset);
    rp->heads = static_cast<std::uint32_t>(heads);
    rp->head_dim = static_cast<std::uint32_t>(head_dim);
    rp->pairs = static_cast<std::uint32_t>(pairs);
    rp->pad0 = interleaved_pairs ? 1u : 0u;
    auto* krp = reinterpret_cast<RopeParams*>(base + kRopeParamOffset2);
    krp->heads = static_cast<std::uint32_t>(kv_heads);
    krp->head_dim = static_cast<std::uint32_t>(head_dim);
    krp->pairs = static_cast<std::uint32_t>(pairs);
    krp->pad0 = interleaved_pairs ? 1u : 0u;
    auto* ap = reinterpret_cast<AttnParams*>(base + kAttnParamOffset);
    ap->heads = static_cast<std::uint32_t>(heads);
    ap->kv_heads = static_cast<std::uint32_t>(kv_heads);
    ap->head_dim = static_cast<std::uint32_t>(head_dim);
    ap->context = static_cast<std::uint32_t>(s.kv_context);
    ap->first_pos = static_cast<std::uint32_t>(first_pos);
    ap->pos = static_cast<std::uint32_t>(pos);
    ap->scores_off = 0;
    ap->out_off = static_cast<std::uint32_t>(scores_floats);
    ap->inv_scale = 1.0f / std::sqrt(static_cast<float>(head_dim));
    ap->pad0 = ap->pad1 = ap->pad2 = 0.0f;
    const std::size_t stride = s.kv_heads * s.kv_context * s.kv_head_dim * sizeof(float);
    const std::size_t dst = layer * stride + pos * kv_bytes;
    // Direct append binding offset must be 256B aligned (root UAV rule); see the
    // pipeline path for the full rationale.
    const bool k_direct = kv_direct_enabled() && (dst % 256 == 0);
    const std::uint32_t kv_base =
        static_cast<std::uint32_t>(layer * kv_heads * s.kv_context * head_dim);
    ap->kv_base = kv_base;
    ap->v_base = kv_base;

    const std::uint64_t pb = s.params->GetGPUVirtualAddress();
    const std::uint64_t a_base = s.ybuf->GetGPUVirtualAddress();
    const std::uint64_t b_base = s.fbuf->GetGPUVirtualAddress();
    const std::uint64_t c_base = s.hbuf->GetGPUVirtualAddress();
    const std::uint64_t x_gva = s.xbuf->GetGPUVirtualAddress();

    auto groups = [](std::size_t rows) {
        return static_cast<UINT>((rows + kRowsPerGroup - 1) / kRowsPerGroup);
    };
    // out_gva is absolute: the QKV and FFN matvecs write into arena B, the
    // attention-output matvec into arena A, so a single fixed base would be wrong.
    auto gemv = [&](std::uint64_t slot, ID3D12Resource* wq, std::uint64_t ws,
                    std::uint64_t in_gva, std::uint64_t out_gva, std::size_t rows) {
        s.list->SetPipelineState(s.pso_gemv.Get());
        s.list->SetComputeRootConstantBufferView(0, pb + slot);
        s.list->SetComputeRootShaderResourceView(1, wq->GetGPUVirtualAddress());
        s.list->SetComputeRootShaderResourceView(2, ws);
        s.list->SetComputeRootShaderResourceView(3, in_gva);
        s.list->SetComputeRootUnorderedAccessView(5, out_gva);
        s.list->Dispatch(groups(rows), 1, 1);
    };

    const bool use_dp4a = dp4a_enabled() && s.pso_gemv_dp4a != nullptr &&
                          s.pso_quantize_acts != nullptr;
    // Producer-fused quantize (ZEN_D3D12_DP4A_FUSEQ=1, needs use_dp4a): the
    // producer dispatches write the qact int8/scale streams themselves and
    // the 4 standalone quantize dispatches are skipped. The UAV barrier
    // ordering producer writes before the DP4A GEMV reads is kept. The O
    // site also needs head_dim % 32 == 0 (block/head alignment), else it
    // alone falls back to the separate quantize.
    const bool fuseq_pso = dp4a_fuseq_enabled() && s.pso_rms_fuse != nullptr &&
                           s.pso_silu_fuse != nullptr && s.pso_attn_fuse != nullptr;
    const bool use_fuseq_rms = use_dp4a && fuseq_pso;
    const bool use_fuseq_attn = use_fuseq_rms && (head_dim % kElemsPerBlock) == 0;
    const bool use_fuseq_silu = use_fuseq_rms;
    // DP4A decode gateway (mirrors the pipeline one): each site group writes its
    // own 256B QuantParams slot (kQAct* file-scope) because the GPU reads
    // upload-heap CBVs at execution time. The staging lives in s.qact (its own
    // UAV-only resource), read back as UAVs (u1/u2) - only the barrier orders
    // the writes. One layer per call here, so no per-layer overwrite reasoning
    // is needed.
    auto write_quant = [&](std::uint64_t slot, std::size_t cols) {
        auto* q = reinterpret_cast<QuantParams*>(
            static_cast<std::uint8_t*>(s.params_cpu) + slot);
        q->blocks = static_cast<std::uint32_t>(cols / kElemsPerBlock);
        q->columns = static_cast<std::uint32_t>(cols);
    };
    const std::uint64_t qact_base = s.qact->GetGPUVirtualAddress();
    auto qact_to_nsr = [&]() {
        // Kept as a no-op for the call sites: qact is UAV-only now.
        (void)s;
    };
    auto qact_to_uav = [&]() { (void)s; };
    auto quantize = [&](std::uint64_t site_slot, std::uint64_t in_gva, std::size_t cols) {
        write_quant(site_slot, cols);
        s.list->SetPipelineState(s.pso_quantize_acts.Get());
        s.list->SetComputeRootConstantBufferView(0, pb + site_slot);
        s.list->SetComputeRootShaderResourceView(1, in_gva);
        s.list->SetComputeRootUnorderedAccessView(5, qact_base);
        // The scale table is a RWStructuredBuffer (u1), so it goes through the
        // u1 UAV root slot (6), not a t-register SRV slot.
        s.list->SetComputeRootUnorderedAccessView(6, qact_base + qact_acts_span);
        s.list->Dispatch(static_cast<UINT>((cols / 32 + 255) / 256), 1, 1);
    };
    auto gemv_dp4a = [&](std::uint64_t slot, ID3D12Resource* wq, std::uint64_t ws,
                         std::size_t cols, std::uint64_t out_gva, std::size_t rows) {
        (void)cols;  // row span comes from the GemvParams at `slot`
        s.list->SetPipelineState(s.pso_gemv_dp4a.Get());
        s.list->SetComputeRootConstantBufferView(0, pb + slot);
        s.list->SetComputeRootShaderResourceView(1, wq->GetGPUVirtualAddress());
        s.list->SetComputeRootShaderResourceView(2, ws);
        // UAV-only staging inputs (u1/u2) - see the gateway comment.
        s.list->SetComputeRootUnorderedAccessView(6, qact_base);
        s.list->SetComputeRootUnorderedAccessView(7, qact_base + qact_acts_span);
        s.list->SetComputeRootUnorderedAccessView(5, out_gva);
        s.list->Dispatch(groups(rows), 1, 1);
    };
    auto gemv_auto = [&](std::uint64_t slot, ID3D12Resource* wq, std::uint64_t ws,
                         std::uint64_t in_gva, std::uint64_t out_gva, std::size_t rows,
                         std::size_t cols) {
        if (use_dp4a) {
            gemv_dp4a(slot, wq, ws, cols, out_gva, rows);
        } else {
            gemv(slot, wq, ws, in_gva, out_gva, rows);
        }
    };

    s.allocator->Reset();
    s.list->Reset(s.allocator.Get(), use_fuseq_rms ? s.pso_rms_fuse.Get() : s.pso_rms.Get());
    s.list->SetComputeRootSignature(s.root.Get());
    s.current_comp = Comp::Projections;
    // Stamp 0 opens the layer, 1 closes the attention half (norm/QKV/rope/attention/
    // attn_output/residual), 2 closes the FFN half, 3 closes the readback copy, so the
    // trace can separate the two halves and the copy instead of billing the layer as one
    // block.
    if (s.trace) {
        s.list->EndQuery(s.ts_heap.Get(), D3D12_QUERY_TYPE_TIMESTAMP, 0);
    }

    // 1. A.h = rmsnorm(x, attn_norm). A starts UNORDERED_ACCESS.
    s.list->SetComputeRootConstantBufferView(0, pb + kRms1);
    s.list->SetComputeRootShaderResourceView(1, x_gva);
    s.list->SetComputeRootShaderResourceView(2, s.nbuf->GetGPUVirtualAddress());
    s.list->SetComputeRootUnorderedAccessView(5, a_base + a_h);
    if (use_fuseq_rms) {
        s.list->SetComputeRootUnorderedAccessView(8, qact_base);
        s.list->SetComputeRootUnorderedAccessView(9, qact_base + qact_acts_span);
    }
    s.list->Dispatch(1, 1, 1);

    // 2-4. Q|K|V matvecs read A.h, write B. A becomes SRV, B stays UAV.
    // KVDIRECT: the v matvec targets the vcache row directly (exactly kv_width floats
    // at the bound UAV), so v never round-trips through arena B.
    transition(s, s.ybuf.Get(), D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
               D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
    if (use_dp4a) {
        // One quantize for the shared Q/K/V input; the staging buffer (s.qact,
        // its own UAV-only resource) keeps the DP4A matvec UAV reads legal while
        // arena B continues to be written as UAV. When rms1 fused (use_fuseq_rms)
        // it already wrote both streams, so only the barrier remains.
        if (!use_fuseq_rms) {
            quantize(kQActQkv, a_base + a_h, hidden);
        }
        uav_barrier(s, s.qact.Get());
        qact_to_nsr();
    }
    gemv_auto(kGemvBase + 0, qq.Get(), qs, a_base + a_h, b_base + b_q, q_width, hidden);
    gemv_auto(kGemvBase + 256, kq.Get(), ks, a_base + a_h, b_base + b_k, kv_width, hidden);
    gemv_auto(kGemvBase + 512, vq.Get(), vs, a_base + a_h,
              k_direct ? (s.vcache->GetGPUVirtualAddress() + dst) : (b_base + b_v), kv_width,
              hidden);
    if (use_dp4a) {
        qact_to_uav();  // restore the staging write state for the next site
    }

    // 5/6. RoPE on q and k: read B, write A.
    transition(s, s.fbuf.Get(), D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
               D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
    transition(s, s.ybuf.Get(), D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
               D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
    s.list->SetPipelineState(s.pso_rope.Get());
    s.list->SetComputeRootConstantBufferView(0, pb + kRopeParamOffset);
    s.list->SetComputeRootShaderResourceView(1, b_base + b_q);
    s.list->SetComputeRootShaderResourceView(2, s.dcos->GetGPUVirtualAddress());
    s.list->SetComputeRootShaderResourceView(3, s.dsin->GetGPUVirtualAddress());
    s.list->SetComputeRootUnorderedAccessView(5, a_base + a_qr);
    s.list->Dispatch(static_cast<UINT>((q_width + 255) / 256), 1, 1);

    s.list->SetComputeRootConstantBufferView(0, pb + kRopeParamOffset2);
    s.list->SetComputeRootShaderResourceView(1, b_base + b_k);
    s.list->SetComputeRootUnorderedAccessView(
        5, k_direct ? (s.kcache->GetGPUVirtualAddress() + dst) : (a_base + a_kr));
    s.list->Dispatch(static_cast<UINT>((kv_width + 255) / 256), 1, 1);

    // 7. Append k and v at this position. KVDIRECT: both rows were written by the
    // dispatches above (k by rope-k, v by the v matvec), so only a UAV barrier is
    // needed; the legacy path keeps both CopyBufferRegions, now cycling the caches
    // through COPY_DEST from their permanent UNORDERED_ACCESS state.
    D3D12_RESOURCE_STATES fbuf_after_append = D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE;
    if (k_direct) {
        uav_barrier(s, nullptr);
    } else {
        fbuf_after_append = D3D12_RESOURCE_STATE_COPY_SOURCE;
        transition(s, s.ybuf.Get(), D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                   D3D12_RESOURCE_STATE_COPY_SOURCE);
        transition(s, s.fbuf.Get(), D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
                   D3D12_RESOURCE_STATE_COPY_SOURCE);
        transition(s, s.kcache.Get(), D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                   D3D12_RESOURCE_STATE_COPY_DEST);
        transition(s, s.vcache.Get(), D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                   D3D12_RESOURCE_STATE_COPY_DEST);
        s.list->CopyBufferRegion(s.kcache.Get(), dst, s.ybuf.Get(), a_kr, kv_bytes);
        s.list->CopyBufferRegion(s.vcache.Get(), dst, s.fbuf.Get(), b_v, kv_bytes);
        transition(s, s.kcache.Get(), D3D12_RESOURCE_STATE_COPY_DEST,
                   D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
        transition(s, s.vcache.Get(), D3D12_RESOURCE_STATE_COPY_DEST,
                   D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
        transition(s, s.ybuf.Get(), D3D12_RESOURCE_STATE_COPY_SOURCE,
                   D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
    }

    // 8. Attention: read A.qr and the caches (as UAVs; slice offset in the cbuffer),
    // write the scratch UAV.
    if (k_direct) {
        // rope-q wrote a_qr through u0, so ybuf is in UAV; the kernel reads it as SRV.
        transition(s, s.ybuf.Get(), D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                   D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
    }
    transition(s, s.datt.Get(), D3D12_RESOURCE_STATE_COMMON,
               D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
    if (use_fuseq_attn) {
        s.list->SetPipelineState(s.pso_attn_fuse.Get());
        s.list->SetComputeRootConstantBufferView(0, pb + kAttnParamOffset);
        s.list->SetComputeRootShaderResourceView(1, a_base + a_qr);
        s.list->SetComputeRootUnorderedAccessView(6, s.kcache->GetGPUVirtualAddress());
        s.list->SetComputeRootUnorderedAccessView(7, s.vcache->GetGPUVirtualAddress());
        s.list->SetComputeRootUnorderedAccessView(5, s.datt->GetGPUVirtualAddress());
        s.list->SetComputeRootUnorderedAccessView(8, qact_base);
        s.list->SetComputeRootUnorderedAccessView(9, qact_base + qact_acts_span);
        // One 32-thread group per head, so the grid width is exactly `heads`.
        s.list->Dispatch(static_cast<UINT>(heads), 1, 1);
    } else {
        // attention2 (a2): two heads per 64-thread group, grid = ceil(heads/2).
        // The fuseq variant above has its own 1-head grid and is untouched:
        // it only runs under ZEN_D3D12_DP4A=1, out of scope for this gate.
        const bool a2 = use_attn2(s, pos);
        s.list->SetPipelineState(a2 ? s.pso_attn2.Get() : s.pso_attn.Get());
        s.list->SetComputeRootConstantBufferView(0, pb + kAttnParamOffset);
        s.list->SetComputeRootShaderResourceView(1, a_base + a_qr);
        s.list->SetComputeRootUnorderedAccessView(6, s.kcache->GetGPUVirtualAddress());
        s.list->SetComputeRootUnorderedAccessView(7, s.vcache->GetGPUVirtualAddress());
        s.list->SetComputeRootUnorderedAccessView(5, s.datt->GetGPUVirtualAddress());
        s.list->Dispatch(a2 ? static_cast<UINT>((heads + 1) / 2) : static_cast<UINT>(heads), 1, 1);
    }
    if (kv_direct_enabled()) {
        // Order this layer's cache reads before any later cache write (WAR hazard).
        uav_barrier(s, nullptr);
    }

    // 9. attn_output matvec: read the attention result, write A.t0.
    transition(s, s.datt.Get(), D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
               D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
    transition(s, s.ybuf.Get(), D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
               D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
    if (use_dp4a) {
        // The staging buffer is a separate resource, so the o site needs no
        // fbuf transition dance at all (same reasoning as the pipeline o site):
        // quantize (UAV write) -> UAV barrier -> UAV->NSR -> DP4A matvec
        // (SRV read of the tail, UAV write of arena A) -> NSR->UAV, and the
        // append state of fbuf is untouched. When attention fused
        // (use_fuseq_attn), only the ordering barrier remains.
        if (!use_fuseq_attn) {
            quantize(kQActO, s.datt->GetGPUVirtualAddress() + scores_floats * sizeof(float), q_width);
        }
        uav_barrier(s, s.qact.Get());
        qact_to_nsr();
        gemv_dp4a(kGemvBase + 768, oq.Get(), os_, q_width, a_base + a_t0, hidden);
        qact_to_uav();
    } else {
        gemv(kGemvBase + 768, oq.Get(), os_, s.datt->GetGPUVirtualAddress() +
                                                  scores_floats * sizeof(float),
             a_base + a_t0, hidden);
    }
    transition(s, s.datt.Get(), D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
               D3D12_RESOURCE_STATE_COMMON);

    // 10. C.h1 = A.t0 + x.
    transition(s, s.ybuf.Get(), D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
               D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
    s.list->SetPipelineState(s.pso_addn.Get());
    s.list->SetComputeRootConstantBufferView(0, pb + kAdd1);
    s.list->SetComputeRootShaderResourceView(1, a_base + a_t0);
    s.list->SetComputeRootShaderResourceView(2, x_gva);
    s.list->SetComputeRootUnorderedAccessView(5, c_base);
    s.list->Dispatch(static_cast<UINT>((hidden + 255) / 256), 1, 1);

    if (s.trace) {
        s.list->EndQuery(s.ts_heap.Get(), D3D12_QUERY_TYPE_TIMESTAMP, 1);
    }

    // 11. A.h2 = rmsnorm(C.h1, ffn_norm).
    transition(s, s.hbuf.Get(), D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
               D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
    transition(s, s.ybuf.Get(), D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
               D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
    if (use_fuseq_rms) {
        s.list->SetPipelineState(s.pso_rms_fuse.Get());
        s.list->SetComputeRootConstantBufferView(0, pb + kRms2);
        s.list->SetComputeRootShaderResourceView(1, c_base);
        s.list->SetComputeRootShaderResourceView(2, s.wbuf->GetGPUVirtualAddress());
        s.list->SetComputeRootUnorderedAccessView(5, a_base + a_h2);
        s.list->SetComputeRootUnorderedAccessView(8, qact_base);
        s.list->SetComputeRootUnorderedAccessView(9, qact_base + qact_acts_span);
        s.list->Dispatch(1, 1, 1);
    } else {
        s.list->SetPipelineState(s.pso_rms.Get());
        s.list->SetComputeRootConstantBufferView(0, pb + kRms2);
        s.list->SetComputeRootShaderResourceView(1, c_base);
        s.list->SetComputeRootShaderResourceView(2, s.wbuf->GetGPUVirtualAddress());
        s.list->SetComputeRootUnorderedAccessView(5, a_base + a_h2);
        s.list->Dispatch(1, 1, 1);
    }

    // 12/13. gate|up from A.h2 into B.
    transition(s, s.ybuf.Get(), D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
               D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
    transition(s, s.fbuf.Get(), fbuf_after_append, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
    if (use_dp4a) {
        // Both gate and up read A.h2, so one quantize serves both matvecs; the
        // staging buffer (s.qact) is UAV on entry (the previous site's closing
        // transition restored it). When rms2 fused, only the barrier remains.
        if (!use_fuseq_rms) {
            quantize(kQActGu, a_base + a_h2, hidden);
        }
        uav_barrier(s, s.qact.Get());
        qact_to_nsr();
    }
    gemv_auto(kGemvBase + 1024, gq.Get(), gs, a_base + a_h2, b_base + b_g, ffn_rows, hidden);
    gemv_auto(kGemvBase + 1280, uq.Get(), us, a_base + a_h2, b_base + b_u, ffn_rows, hidden);
    if (use_dp4a) {
        qact_to_uav();  // restore the staging write state for the next site
    }

    // 14. A.f = silu(B.g) * B.u
    transition(s, s.fbuf.Get(), D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
               D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
    transition(s, s.ybuf.Get(), D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
               D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
    if (use_fuseq_silu) {
        s.list->SetPipelineState(s.pso_silu_fuse.Get());
        s.list->SetComputeRootConstantBufferView(0, pb + kSilu);
        s.list->SetComputeRootShaderResourceView(1, b_base + b_g);
        s.list->SetComputeRootShaderResourceView(2, b_base + b_u);
        s.list->SetComputeRootUnorderedAccessView(5, a_base + a_f);
        s.list->SetComputeRootUnorderedAccessView(8, qact_base);
        s.list->SetComputeRootUnorderedAccessView(9, qact_base + qact_acts_span);
        s.list->Dispatch(static_cast<UINT>((ffn_rows / 32 + 255) / 256), 1, 1);
    } else {
        s.list->SetPipelineState(s.pso_silu.Get());
        s.list->SetComputeRootConstantBufferView(0, pb + kSilu);
        s.list->SetComputeRootShaderResourceView(1, b_base + b_g);
        s.list->SetComputeRootShaderResourceView(2, b_base + b_u);
        s.list->SetComputeRootUnorderedAccessView(5, a_base + a_f);
        s.list->Dispatch(static_cast<UINT>((ffn_rows + 255) / 256), 1, 1);
    }

    // 15. B.d = down @ A.f
    transition(s, s.ybuf.Get(), D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
               D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
    transition(s, s.fbuf.Get(), D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
               D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
    if (use_dp4a) {
        if (!use_fuseq_silu) {
            quantize(kQActDown, a_base + a_f, ffn_rows);
        }
        uav_barrier(s, s.qact.Get());
        qact_to_nsr();
    }
    gemv_auto(kGemvBase + 1536, dq_.Get(), ds, a_base + a_f, b_base + b_d, hidden, ffn_rows);
    if (use_dp4a) {
        qact_to_uav();  // restore the staging write state for the next call
    }

    // 16. A.fin = C.h1 + B.d
    transition(s, s.fbuf.Get(), D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
               D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
    transition(s, s.ybuf.Get(), D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
               D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
    s.list->SetPipelineState(s.pso_addn.Get());
    s.list->SetComputeRootConstantBufferView(0, pb + kAdd2);
    s.list->SetComputeRootShaderResourceView(1, c_base);
    s.list->SetComputeRootShaderResourceView(2, b_base + b_d);
    s.list->SetComputeRootUnorderedAccessView(5, a_base + a_fin);
    s.list->Dispatch(static_cast<UINT>((hidden + 255) / 256), 1, 1);

    // 17. Read back only the hidden state. Restore every buffer to the state its next
    // user assumes: A and B UNORDERED_ACCESS (their creation state), C likewise, and
    // the attention scratch to COMMON, which is where attn_block_locked expects it.
    if (s.trace) {
        s.list->EndQuery(s.ts_heap.Get(), D3D12_QUERY_TYPE_TIMESTAMP, 2);
    }
    transition(s, s.ybuf.Get(), D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
               D3D12_RESOURCE_STATE_COPY_SOURCE);
    s.list->CopyBufferRegion(s.yread.Get(), 0, s.ybuf.Get(), a_fin, hidden_bytes);
    transition(s, s.ybuf.Get(), D3D12_RESOURCE_STATE_COPY_SOURCE,
               D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
    transition(s, s.fbuf.Get(), D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
               D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
    transition(s, s.hbuf.Get(), D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
               D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
    if (s.trace) {
        s.list->EndQuery(s.ts_heap.Get(), D3D12_QUERY_TYPE_TIMESTAMP, 3);
        s.list->ResolveQueryData(s.ts_heap.Get(), D3D12_QUERY_TYPE_TIMESTAMP, 0, 4,
                                 s.ts_read.Get(), 0);
    }
    s.list->Close();

    if (!execute_and_wait(s)) {
        ++s.stats.fallbacks;
        return false;
    }
    // This call wrote position `pos` of `layer` in the submission that just completed.
    kv_resident_merge(s, layer, pos, 1);

    void* mapped = nullptr;
    const D3D12_RANGE read_range{0, hidden_bytes};
    if (FAILED(s.yread->Map(0, &read_range, &mapped))) {
        ++s.stats.fallbacks;
        return false;
    }
    if (s.trace) {
        std::uint64_t dev = 0;
        accumulate_gpu_us(s, dev, 0, 1);
        note_dev(s, Comp::Projections, dev);
        dev = 0;
        accumulate_gpu_us(s, dev, 1, 2);
        note_dev(s, Comp::FfnFused, dev);
    }
    std::memcpy(out, mapped, hidden_bytes);
    const D3D12_RANGE written{0, 0};
    s.yread->Unmap(0, &written);
    // Exact: 15 base + up to 4 standalone quantizes DP4A adds (0 when FUSEQ
    // fused them all, 1 when only the O site fell back).
    s.stats.dispatches += static_cast<std::uint64_t>(
        15u + (use_dp4a ? (use_fuseq_attn ? 0u : (use_fuseq_rms ? 1u : 4u)) : 0u));
    ++s.stats.batches;
    return true;
}

bool ffn_residual_fused(const std::uint8_t* attn_out_w, const std::uint8_t* gate_w,
                        const std::uint8_t* up_w, const std::uint8_t* down_w,
                        const float* norm_weight, const float* x, const float* attn_out,
                        float* out, std::size_t hidden, std::size_t attn_width,
                        std::size_t ffn_rows, float epsilon) noexcept {
    if (!attn_out_w || !gate_w || !up_w || !down_w || !norm_weight || !x || !attn_out || !out) {
        return false;
    }
    State& s = state();
    std::lock_guard<std::mutex> lock(s.mutex);
    if (!init_locked(s)) {
        return false;
    }
    if (!ffn_residual_fused_locked(s, attn_out_w, gate_w, up_w, down_w, norm_weight, x, attn_out,
                                   out, hidden, attn_width, ffn_rows, epsilon)) {
        ++s.stats.fallbacks;
        return false;
    }
    return true;
}

bool residual_add(const float* a, const float* b, float* out, std::size_t count) noexcept {
    if (!a || !b || !out || !count) {
        return false;
    }
    State& s = state();
    std::lock_guard<std::mutex> lock(s.mutex);
    if (!init_locked(s)) {
        return false;
    }
    if (!addn_locked(s, a, b, out, count)) {
        ++s.stats.fallbacks;
        return false;
    }
    return true;
}

// SiLU(gate)*up for prefill, host in / host out (mirrors rms_norm_locked /
// addn_locked). One submit. The prefill hot path fuses this into
// ffn_prefill_fused instead of paying a submit for it; this entry exists so
// the SiLU kernel has a standalone parity surface and a fallback when the
// fused path declines.
bool silu_mul_locked(State& s, const float* gate, const float* up, float* out,
                     std::size_t count) {
    if (!count || count > 0xFFFFFFFFu) {
        return false;
    }
    const std::size_t bytes = count * sizeof(float);
    if (!reserve_scratch(s, bytes, bytes)) {
        return false;
    }
    std::memcpy(s.x_cpu, gate, bytes);

    if (!ensure_upload(s.wbuf, s.w_cpu, s.w_cap, s.device.Get(), bytes)) {
        return false;
    }
    std::memcpy(s.w_cpu, up, bytes);

    // Slot 3072 is clear of the batch range (512..2560), the addn slots
    // (768, 2560/2816), rope (1024/1536), attention (1280) and the pipeline
    // range (4096+), so no in-flight shape aliases this submission's params.
    constexpr std::uint64_t kSiluParamOffset = 3072;
    auto* params =
        reinterpret_cast<SiluParams*>(static_cast<std::uint8_t*>(s.params_cpu) + kSiluParamOffset);
    params->count = static_cast<std::uint32_t>(count);
    params->pad0 = params->pad1 = params->pad2 = 0;

    const UINT groups = static_cast<UINT>((count + 255) / 256);

    s.current_comp = Comp::Residual;
    s.allocator->Reset();
    s.list->Reset(s.allocator.Get(), s.pso_silu.Get());
    s.list->SetComputeRootSignature(s.root.Get());
    s.list->SetComputeRootConstantBufferView(0, s.params->GetGPUVirtualAddress() + kSiluParamOffset);
    s.list->SetComputeRootShaderResourceView(1, s.xbuf->GetGPUVirtualAddress());
    s.list->SetComputeRootShaderResourceView(2, s.wbuf->GetGPUVirtualAddress());
    s.list->SetComputeRootUnorderedAccessView(5, s.ybuf->GetGPUVirtualAddress());
    s.list->Dispatch(groups, 1, 1);

    transition(s, s.ybuf.Get(), D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
               D3D12_RESOURCE_STATE_COPY_SOURCE);
    s.list->CopyBufferRegion(s.yread.Get(), 0, s.ybuf.Get(), 0, bytes);
    transition(s, s.ybuf.Get(), D3D12_RESOURCE_STATE_COPY_SOURCE,
               D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
    s.list->Close();

    if (!execute_and_wait(s)) {
        return false;
    }

    void* mapped = nullptr;
    const D3D12_RANGE read_range{0, bytes};
    if (FAILED(s.yread->Map(0, &read_range, &mapped))) {
        return false;
    }
    std::memcpy(out, mapped, bytes);
    const D3D12_RANGE written{0, 0};
    s.yread->Unmap(0, &written);
    ++s.stats.dispatches;
    return true;
}

bool silu_mul(const float* gate, const float* up, float* out, std::size_t count) noexcept {
    if (!gate || !up || !out || !count) {
        return false;
    }
    State& s = state();
    std::lock_guard<std::mutex> lock(s.mutex);
    if (!init_locked(s)) {
        return false;
    }
    if (!silu_mul_locked(s, gate, up, out, count)) {
        ++s.stats.fallbacks;
        return false;
    }
    return true;
}

// Prefill GEMM variant of ffn_residual_fused_locked: eight dispatches
// (attn_out GEMM, residual add, RMS, gate GEMM, up GEMM, SiLU, down GEMM,
// residual add) in one command list, so gate/up/the SiLU result stay in VRAM
// between the gate/up GEMMs and the down GEMM. Two buffers (ybuf = A,
// fbuf = B) alternate reader/writer roles so no dispatch both reads and
// writes the same resource; every swap is an explicit full-resource
// transition, same pattern as the decode fused path.
bool ffn_prefill_plan_locked(State& s, const std::uint8_t* attn_out_w,
                             const std::uint8_t* gate_w, const std::uint8_t* up_w,
                             const std::uint8_t* down_w, const float* norm_weight,
                             const float* x, const float* attn_out, std::size_t tokens,
                             std::size_t hidden, std::size_t attn_width,
                             std::size_t ffn_rows, float epsilon, bool attn_on_device,
                             bool x_pre_staged, const FfnSlots& slots, FfnPrefillPlan& plan,
                             std::size_t stage_slab, std::size_t stage_slabs) {
    // The legacy DP4A path quantises activations on the host, so it cannot run here:
    // this chain never brings an intermediate back to the host between stages. The
    // integer kernel quantises on the device and keeps every intermediate in device
    // scratch, so this fused chain is exactly where it belongs - three device-resident
    // GEMMs at ~28 TFLOP/s instead of three fp32 GEMMs at ~12 (measured with
    // zen_d3d12_gemm_bench's stamped kernel time: 28-31 vs 12-14 TFLOP/s at t=512).
    // Mirror the single-gemm gate (gemm_opted_in) so ZEN_D3D12_GEMM_EXPERIMENTAL=0
    // still disables every GPU GEMM.
    if (!gemm_opted_in()) {
        return false;
    }
    const bool use_i8 = gemm_i8_enabled() && s.pso_gemm_i8 != nullptr;
    if (!use_i8 && dp4a_enabled()) {
        return false;
    }
    if (!tokens || !hidden || !attn_width || !ffn_rows) {
        return false;
    }
    if (hidden % kElemsPerBlock || attn_width % kElemsPerBlock || ffn_rows % kElemsPerBlock) {
        return false;
    }
    // 32-bit count fields (RMS rows/count, addn count, SiLU count) and the
    // persistent scratch bound the token range; larger prefills stay on the
    // host path instead of growing hundreds of MB of scratch.
    if (tokens > 8192 || hidden > 0xFFFFFFFFu || attn_width > 0xFFFFFFFFu ||
        ffn_rows > 0xFFFFFFFFu) {
        return false;
    }
    const std::uint64_t th = static_cast<std::uint64_t>(tokens) * hidden;
    const std::uint64_t tf = static_cast<std::uint64_t>(tokens) * ffn_rows;
    if (th > 0xFFFFFFFFu || tf > 0xFFFFFFFFu) {
        return false;
    }
    // Attention already on the device (flash wrote fa_out and skipped its readback):
    // the chain reads it there, which is what removes the attention readback and the
    // re-upload of the same buffer per layer.
    if (attn_on_device) {
        if (!s.fa_out ||
            s.fa_cap < static_cast<std::size_t>(tokens) * attn_width * sizeof(float)) {
            return false;
        }
    }
    // Same minimum-work gate the single GEMM honours, applied per projection.
    if (tokens * hidden * attn_width < kMinElements ||
        tokens * ffn_rows * hidden < kMinElements ||
        tokens * hidden * ffn_rows < kMinElements) {
        return false;
    }

    // Resolve every tensor first so a residency eviction cannot invalidate a
    // buffer that an already-recorded dispatch is still reading.
    ComPtr<ID3D12Resource> ao_q, g_q, u_q, d_q;
    std::uint64_t ao_s = 0, g_s = 0, u_s = 0, d_s = 0;
    if (WeightEntry* e = lookup_weights(s, attn_out_w, hidden, attn_width)) {
        ao_q = e->quants;
        ao_s = e->scales_va;
    } else {
        return false;
    }
    if (WeightEntry* e = lookup_weights(s, gate_w, ffn_rows, hidden)) {
        g_q = e->quants;
        g_s = e->scales_va;
    } else {
        return false;
    }
    if (WeightEntry* e = lookup_weights(s, up_w, ffn_rows, hidden)) {
        u_q = e->quants;
        u_s = e->scales_va;
    } else {
        return false;
    }
    if (WeightEntry* e = lookup_weights(s, down_w, hidden, ffn_rows)) {
        d_q = e->quants;
        d_s = e->scales_va;
    } else {
        return false;
    }

    constexpr std::uint64_t kAlign = 256u;
    auto span = [](std::uint64_t bytes) { return (bytes + kAlign - 1) & ~(kAlign - 1); };
    const std::uint64_t hidden_span = span(th * sizeof(float));
    const std::uint64_t ffn_span = span(tf * sizeof(float));

    // A (ybuf): attn projection, normed activation, SiLU result, final output.
    const std::uint64_t a_t0 = 0;
    const std::uint64_t a_h2 = hidden_span;
    const std::uint64_t a_f = a_h2 + hidden_span;
    const std::uint64_t a_fin = a_f + ffn_span;
    const std::uint64_t a_total = a_fin + hidden_span;

    // B (fbuf): residual base, gate, up, down projection.
    const std::uint64_t b_h1 = 0;
    const std::uint64_t b_g = hidden_span;
    const std::uint64_t b_u = b_g + ffn_span;
    const std::uint64_t b_d = b_u + ffn_span;
    const std::uint64_t b_total = b_d + hidden_span;

    constexpr std::uint64_t kCap = 256ull * 1024 * 1024;
    if (a_total > kCap || b_total > kCap) {
        return false;
    }

    if (!reserve_scratch(s, tokens * attn_width * sizeof(float),
                         static_cast<std::size_t>(a_total))) {
        return false;
    }
    if (!s.fbuf || b_total > s.f_cap) {
        s.fbuf.Reset();
        s.fbuf = create_buffer(s.device.Get(), static_cast<std::size_t>(b_total),
                               D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                               D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS);
        if (!s.fbuf) {
            s.f_cap = 0;
            return false;
        }
        s.f_cap = static_cast<std::size_t>(b_total);
    }

    // Split-K, on the same trigger and threshold as the standalone GEMM path
    // (ZEN_D3D12_GEMM_I8_SPLITK=2..8, tokens >= 512): prefill and gemm_q8_0 must agree on
    // when K is split, or the same weights time differently depending on who dispatches.
    // Only the integer kernel has a split build, so a non-i8 selection ignores the flag.
    static const std::uint32_t i8_splitk = [] {
        const char* e = std::getenv("ZEN_D3D12_GEMM_I8_SPLITK");
        const long v = e ? std::strtol(e, nullptr, 10) : 0L;
        return (v >= 2 && v <= 8) ? static_cast<std::uint32_t>(v) : 0u;
    }();
    const bool split = use_i8 && i8_splitk > 1u && tokens >= 512 &&
                       s.pso_gemm_i8_split != nullptr && s.pso_gemm_i8_reduce != nullptr;

    if (split) {
        // One [split][token][row] tile set, sized for the widest projection (gate/up).
        const std::size_t part_bytes =
            static_cast<std::size_t>(tf) * i8_splitk * sizeof(float);
        if (!s.gemm_partials || part_bytes > s.gemm_partials_cap) {
            // Retired rather than reset: a carried list may still be reading the old one.
            retire(s, s.gemm_partials);
            s.gemm_partials = create_buffer(s.device.Get(), part_bytes, D3D12_HEAP_TYPE_DEFAULT,
                                            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                                            D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS);
            if (!s.gemm_partials) {
                s.gemm_partials_cap = 0;
                return false;
            }
            s.gemm_partials_cap = part_bytes;
        }
    }

    const std::size_t x_bytes = tokens * hidden * sizeof(float);
    if (!x_pre_staged && !ensure_upload(s.wbuf, s.w_cpu, s.w_cap, s.device.Get(), x_bytes)) {
        return false;
    }
    // One slab per layer in a carried list: see FfnPrefillPlan::n_src.
    const std::uint64_t n_slab = ((hidden * sizeof(float)) + kAlign - 1) & ~(kAlign - 1);
    if (!ensure_upload(s.nbuf, s.n_cpu, s.n_cap, s.device.Get(),
                       static_cast<std::size_t>(n_slab * stage_slabs))) {
        return false;
    }
    plan.n_src = n_slab * stage_slab;
    if (!attn_on_device) {
        std::memcpy(s.x_cpu, attn_out, tokens * attn_width * sizeof(float));
    }
    // The merged front stages the same residual rows for its attention norm, so staging
    // them again here spent a second 5.2 MB host copy per layer (T=512) on bytes that
    // were already in an upload buffer. It fills in x_src once its own copy is made.
    if (!x_pre_staged) {
        std::memcpy(s.w_cpu, x, x_bytes);
        plan.x_src = s.wbuf->GetGPUVirtualAddress();
    }
    std::memcpy(static_cast<std::uint8_t*>(s.n_cpu) + plan.n_src, norm_weight,
                hidden * sizeof(float));

    // Distinct 256B param slots per dispatch (upload-heap CBVs are read at execution,
    // so a shared slot would make every dispatch use the last written values). The
    // caller supplies them, because the single-submission path shares this parameter
    // buffer with the attention half; FfnSlots{} is the standalone layout.
    const std::uint64_t kGemmBase = slots.gemm_base;
    const std::uint64_t kRmsSlot = slots.rms;
    const std::uint64_t kSiluSlot = slots.silu;
    const std::uint64_t kAddn0 = slots.addn0;
    const std::uint64_t kAddn1 = slots.addn1;
    auto* base = static_cast<std::uint8_t*>(s.params_cpu);
    // Tiling mirrors gemm_batch_locked (v3 > v2 > v1, all bit-identical fp32).
    const bool use_v3 = gemm_v3_enabled() && s.pso_gemm_v3 != nullptr;
    const bool use_v2 = !use_v3 && gemm_v2_enabled() && s.pso_gemm_v2 != nullptr;
    const std::uint32_t tile = use_v3 ? kTokensPerTileV3
                                      : (use_v2 ? kTokensPerTileV2 : kTokensPerTile);
    const std::uint32_t rpg = use_v3 ? kGemmRowsPerGroupV3
                                     : (use_v2 ? kGemmRowsPerGroupV2 : kGemmRowsPerGroup);
    ID3D12PipelineState* gemm_pso = use_i8 ? s.pso_gemm_i8.Get()
                                  : use_v3 ? s.pso_gemm_v3.Get()
                                           : (use_v2 ? s.pso_gemm_v2.Get() : s.pso_gemm.Get());
    auto fill_gemm = [&](std::uint64_t slot, std::size_t rows, std::size_t cols) {
        auto* params = reinterpret_cast<GemmParams*>(base + slot);
        params->rows = static_cast<std::uint32_t>(rows);
        params->blocks_per_row = static_cast<std::uint32_t>(cols / kElemsPerBlock);
        params->token_count = static_cast<std::uint32_t>(tokens);
        // The i8 kernel does not read this; the split build takes its split count from
        // here and q8_0_gemm_i8_reduce reads it back.
        params->tokens_per_tile = (split && cols >= 4096u) ? i8_splitk : tile;
    };
    fill_gemm(kGemmBase, hidden, attn_width);
    fill_gemm(kGemmBase + 256, ffn_rows, hidden);
    fill_gemm(kGemmBase + 512, ffn_rows, hidden);
    fill_gemm(kGemmBase + 768, hidden, ffn_rows);
    auto write_addn = [&](std::uint64_t slot, std::uint64_t count) {
        auto* params = reinterpret_cast<AddnParams*>(base + slot);
        params->count = static_cast<std::uint32_t>(count);
        params->pad0 = params->pad1 = params->pad2 = 0;
    };
    write_addn(kAddn0, th);
    write_addn(kAddn1, th);
    auto* rms = reinterpret_cast<RmsParams*>(base + kRmsSlot);
    rms->count = static_cast<std::uint32_t>(hidden);
    rms->rows = static_cast<std::uint32_t>(tokens);
    rms->epsilon = epsilon;
    rms->pad = 0;
    auto* silu = reinterpret_cast<SiluParams*>(base + kSiluSlot);
    silu->count = static_cast<std::uint32_t>(tf);
    silu->pad0 = silu->pad1 = silu->pad2 = 0;

    const std::uint64_t params_base = s.params->GetGPUVirtualAddress();
    const std::uint64_t a_base = s.ybuf->GetGPUVirtualAddress();
    const std::uint64_t b_base = s.fbuf->GetGPUVirtualAddress();

    // Tile geometry differs: the integer kernel is a 2-D grid of 128-row x 128-token
    // workgroups, the fp32 tiles are 1-D row tiles with an internal token loop.
    auto gemm_groups_x = [&](std::size_t r) {
        return use_i8 ? static_cast<UINT>((r + kGemmRowsPerGroupI8 - 1) / kGemmRowsPerGroupI8)
                      : static_cast<UINT>((r + rpg - 1) / rpg);
    };
    const UINT gemm_groups_y =
        use_i8 ? static_cast<UINT>((tokens + kGemmTokensPerTileI8 - 1) / kGemmTokensPerTileI8)
               : 1u;
    const UINT addn_groups = static_cast<UINT>((th + 255u) / 256u);
    const UINT silu_groups = static_cast<UINT>((tf + 255u) / 256u);

    plan.ao_q = ao_q;
    plan.g_q = g_q;
    plan.u_q = u_q;
    plan.d_q = d_q;
    plan.ao_s = ao_s;
    plan.g_s = g_s;
    plan.u_s = u_s;
    plan.d_s = d_s;
    plan.a_t0 = a_t0;
    plan.a_h2 = a_h2;
    plan.a_f = a_f;
    plan.a_fin = a_fin;
    plan.b_h1 = b_h1;
    plan.b_g = b_g;
    plan.b_u = b_u;
    plan.b_d = b_d;
    plan.slots = slots;
    plan.tokens = tokens;
    plan.hidden = hidden;
    plan.attn_width = attn_width;
    plan.ffn_rows = ffn_rows;
    plan.x_bytes = x_bytes;
    plan.groups_hidden = static_cast<std::uint32_t>(gemm_groups_x(hidden));
    plan.groups_ffn = static_cast<std::uint32_t>(gemm_groups_x(ffn_rows));
    plan.gemm_groups_y = static_cast<std::uint32_t>(gemm_groups_y);
    plan.addn_groups = static_cast<std::uint32_t>(addn_groups);
    plan.silu_groups = static_cast<std::uint32_t>(silu_groups);
    plan.gemm_pso = gemm_pso;
    plan.attn_on_device = attn_on_device;
    plan.split = split;
    plan.splits = split ? i8_splitk : 0u;
    plan.split_pso = split ? s.pso_gemm_i8_split.Get() : nullptr;
    plan.reduce_pso = split ? s.pso_gemm_i8_reduce.Get() : nullptr;
    plan.partials_va = split ? s.gemm_partials->GetGPUVirtualAddress() : 0;
    return true;
}

// Records the FFN half into the command list that is already open (the standalone entry
// opens it; the merged front has it open already). The shared scratch addresses are read
// here rather than captured, because the front may have grown them after the plan.
void ffn_prefill_record_locked(State& s, const FfnPrefillPlan& plan) {
    const std::uint64_t params_base = s.params->GetGPUVirtualAddress();
    const std::uint64_t a_base = s.ybuf->GetGPUVirtualAddress();
    const std::uint64_t b_base = s.fbuf->GetGPUVirtualAddress();
    const std::uint64_t a_t0 = plan.a_t0;
    const std::uint64_t a_h2 = plan.a_h2;
    const std::uint64_t a_f = plan.a_f;
    const std::uint64_t a_fin = plan.a_fin;
    const std::uint64_t b_h1 = plan.b_h1;
    const std::uint64_t b_g = plan.b_g;
    const std::uint64_t b_u = plan.b_u;
    const std::uint64_t b_d = plan.b_d;
    const std::uint64_t kGemmBase = plan.slots.gemm_base;
    const std::uint64_t kRmsSlot = plan.slots.rms;
    const std::uint64_t kSiluSlot = plan.slots.silu;
    const std::uint64_t kAddn0 = plan.slots.addn0;
    const std::uint64_t kAddn1 = plan.slots.addn1;
    const auto& ao_q = plan.ao_q;
    const auto& g_q = plan.g_q;
    const auto& u_q = plan.u_q;
    const auto& d_q = plan.d_q;
    const std::uint64_t ao_s = plan.ao_s;
    const std::uint64_t g_s = plan.g_s;
    const std::uint64_t u_s = plan.u_s;
    const std::uint64_t d_s = plan.d_s;
    const std::size_t tokens = plan.tokens;
    const std::size_t x_bytes = plan.x_bytes;
    const UINT gemm_groups_y = static_cast<UINT>(plan.gemm_groups_y);
    const UINT addn_groups = static_cast<UINT>(plan.addn_groups);
    const UINT silu_groups = static_cast<UINT>(plan.silu_groups);
    const bool attn_on_device = plan.attn_on_device;
    ID3D12PipelineState* gemm_pso = plan.gemm_pso;
    const bool split = plan.split;
    const std::uint32_t splits = plan.splits;
    const std::uint64_t partials_va = plan.partials_va;

    // The merged layer closes its attention half with the flash (or rope) PSO still
    // current, so bind the projection kernel here instead of inheriting whatever the
    // caller left. A standalone FFN list happened to start on this PSO, which is why
    // the merged layer's first stage ran the attention shader and produced garbage.
    s.list->SetPipelineState(gemm_pso);

    // One FFN projection. With split-K on this becomes the pair gemm_locked issues: a
    // dispatch of `splits` K groups into the [split][token][row] partials tile, a UAV
    // barrier, then the reduction into the real destination. Same split order, so the
    // bits match the standalone path rather than merely approximating it.
    auto gemm_stage = [&](std::uint64_t slot, ID3D12Resource* q, std::uint64_t s_va,
                          std::uint64_t src, std::uint64_t dst, std::size_t stage_rows,
                          std::size_t stage_cols, UINT row_groups) {
        s.list->SetComputeRootConstantBufferView(0, params_base + slot);
        s.list->SetComputeRootShaderResourceView(1, q->GetGPUVirtualAddress());
        s.list->SetComputeRootShaderResourceView(2, s_va);
        s.list->SetComputeRootShaderResourceView(3, src);
        s.list->SetComputeRootShaderResourceView(4, src);
        // Only the K-heavy projection pays for the split: the others are 2048 wide, and
        // splitting them only adds a second dispatch plus a partial-tile round trip.
        const bool split_here = split && stage_cols >= 4096u;
        if (!split_here) {
            s.list->SetPipelineState(gemm_pso);
            s.list->SetComputeRootUnorderedAccessView(5, dst);
            s.list->Dispatch(row_groups, gemm_groups_y, 1);
            return;
        }
        s.list->SetPipelineState(plan.split_pso);
        s.list->SetComputeRootUnorderedAccessView(5, partials_va);
        s.list->Dispatch(row_groups, gemm_groups_y, splits);
        uav_barrier(s, s.gemm_partials.Get());
        s.list->SetPipelineState(plan.reduce_pso);
        s.list->SetComputeRootUnorderedAccessView(5, dst);
        s.list->SetComputeRootUnorderedAccessView(6, partials_va);
        const UINT elements = static_cast<UINT>(tokens * stage_rows);
        (void)elements;
        s.list->Dispatch((elements + 255u) / 256u, 1, 1);
        // The next stage's split writes the partials this reduction just read.
        uav_barrier(s, s.gemm_partials.Get());
        s.list->SetPipelineState(gemm_pso);
    };

    // 1. attn_output GEMM: A.t0 = W_attn @ att  (input staged on xbuf, or read
    // straight out of fa_out when flash left it on the device).
    const std::uint64_t attn_va = attn_on_device
                                      ? s.fa_out->GetGPUVirtualAddress()
                                      : s.xbuf->GetGPUVirtualAddress();
    if (attn_on_device) {
        transition(s, s.fa_out.Get(), D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                   D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
    }
    gemm_stage(kGemmBase, ao_q.Get(), ao_s, attn_va, a_base + a_t0, plan.hidden,
               plan.attn_width, static_cast<UINT>(plan.groups_hidden));

    // 2. residual: B.h1 = A.t0 + x  (addn reads A.t0, so A becomes an SRV).
    transition(s, s.ybuf.Get(), D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
               D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
    s.list->SetPipelineState(s.pso_addn.Get());
    s.list->SetComputeRootConstantBufferView(0, params_base + kAddn0);
    s.list->SetComputeRootShaderResourceView(1, a_base + a_t0);
    s.list->SetComputeRootShaderResourceView(2, plan.x_src);
    s.list->SetComputeRootUnorderedAccessView(5, b_base + b_h1);
    s.list->Dispatch(addn_groups, 1, 1);

    // 3. FFN norm over T rows: A.h2 = rmsnorm(B.h1)  (B becomes the SRV).
    transition(s, s.fbuf.Get(), D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
               D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
    transition(s, s.ybuf.Get(), D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
               D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
    s.list->SetPipelineState(s.pso_rms.Get());
    s.list->SetComputeRootConstantBufferView(0, params_base + kRmsSlot);
    s.list->SetComputeRootShaderResourceView(1, b_base + b_h1);
    s.list->SetComputeRootShaderResourceView(2, s.nbuf->GetGPUVirtualAddress() + plan.n_src);
    s.list->SetComputeRootUnorderedAccessView(5, a_base + a_h2);
    s.list->Dispatch(static_cast<UINT>(tokens), 1, 1);

    if (s.trace) {
        s.list->EndQuery(s.ts_heap.Get(), D3D12_QUERY_TYPE_TIMESTAMP, ts::kStageFfnPre);
    }

    // 4/5. gate and up GEMMs from the normed rows into B (no state change
    // between them: both read the same A.h2 and write the same B resource).
    transition(s, s.ybuf.Get(), D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
               D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
    transition(s, s.fbuf.Get(), D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
               D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
    s.list->SetPipelineState(gemm_pso);
    gemm_stage(kGemmBase + 256, g_q.Get(), g_s, a_base + a_h2, b_base + b_g, plan.ffn_rows,
               plan.hidden, static_cast<UINT>(plan.groups_ffn));

    gemm_stage(kGemmBase + 512, u_q.Get(), u_s, a_base + a_h2, b_base + b_u, plan.ffn_rows,
               plan.hidden, static_cast<UINT>(plan.groups_ffn));
    if (s.trace) {
        s.list->EndQuery(s.ts_heap.Get(), D3D12_QUERY_TYPE_TIMESTAMP, ts::kStageSilu);
    }

    // 6. SiLU(gate)*up into A.f  (B becomes the SRV again).
    transition(s, s.fbuf.Get(), D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
               D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
    transition(s, s.ybuf.Get(), D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
               D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
    s.list->SetPipelineState(s.pso_silu.Get());
    s.list->SetComputeRootConstantBufferView(0, params_base + kSiluSlot);
    s.list->SetComputeRootShaderResourceView(1, b_base + b_g);
    s.list->SetComputeRootShaderResourceView(2, b_base + b_u);
    s.list->SetComputeRootUnorderedAccessView(5, a_base + a_f);
    s.list->Dispatch(silu_groups, 1, 1);

    if (s.trace) {
        s.list->EndQuery(s.ts_heap.Get(), D3D12_QUERY_TYPE_TIMESTAMP, ts::kStageDown);
    }

    // 7. down GEMM: B.d = W_down @ A.f
    transition(s, s.ybuf.Get(), D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
               D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
    transition(s, s.fbuf.Get(), D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
               D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
    s.list->SetPipelineState(gemm_pso);
    gemm_stage(kGemmBase + 768, d_q.Get(), d_s, a_base + a_f, b_base + b_d, plan.hidden,
               plan.ffn_rows, static_cast<UINT>(plan.groups_hidden));
    if (s.trace) {
        s.list->EndQuery(s.ts_heap.Get(), D3D12_QUERY_TYPE_TIMESTAMP, ts::kStageAddn);
    }

    // 8. final residual: A.fin = B.h1 + B.d
    transition(s, s.fbuf.Get(), D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
               D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
    transition(s, s.ybuf.Get(), D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
               D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
    s.list->SetPipelineState(s.pso_addn.Get());
    s.list->SetComputeRootConstantBufferView(0, params_base + kAddn1);
    s.current_comp = Comp::FfnFused;
    s.list->SetComputeRootShaderResourceView(1, b_base + b_d);
    s.list->SetComputeRootShaderResourceView(2, b_base + b_h1);
    s.list->SetComputeRootUnorderedAccessView(5, a_base + a_fin);
    s.list->Dispatch(addn_groups, 1, 1);

    if (s.trace) {
        s.list->EndQuery(s.ts_heap.Get(), D3D12_QUERY_TYPE_TIMESTAMP, ts::kStageFfnAddnEnd);
        s.list->EndQuery(s.ts_heap.Get(), D3D12_QUERY_TYPE_TIMESTAMP, 1);
    }
    transition(s, s.ybuf.Get(), D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
               D3D12_RESOURCE_STATE_COPY_SOURCE);
    if (plan.copy_out) {
        s.list->CopyBufferRegion(s.yread.Get(), 0, s.ybuf.Get(), a_fin, x_bytes);
    }
    transition(s, s.ybuf.Get(), D3D12_RESOURCE_STATE_COPY_SOURCE,
               D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
    if (attn_on_device) {
        // fa_out's resting state between calls, which is where flash expects to find it.
        transition(s, s.fa_out.Get(), D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
                   D3D12_RESOURCE_STATE_COPY_SOURCE);
    }
}

// The whole FFN half in its own submission: plan (stage + reserve) -> record -> submit.
bool ffn_prefill_fused_locked(State& s, const std::uint8_t* attn_out_w, const std::uint8_t* gate_w,
                              const std::uint8_t* up_w, const std::uint8_t* down_w,
                              const float* norm_weight, const float* x, const float* attn_out,
                              float* out, std::size_t tokens, std::size_t hidden,
                              std::size_t attn_width, std::size_t ffn_rows, float epsilon,
                              bool attn_on_device) {
    FfnPrefillPlan plan;
    if (!ffn_prefill_plan_locked(s, attn_out_w, gate_w, up_w, down_w, norm_weight, x, attn_out,
                                 tokens, hidden, attn_width, ffn_rows, epsilon, attn_on_device,
                                 false, FfnSlots{}, plan)) {
        return false;
    }
    s.allocator->Reset();
    s.list->Reset(s.allocator.Get(), plan.gemm_pso);
    s.list->SetComputeRootSignature(s.root.Get());
    // This path finishes on the host: the device copy is not this layer's output.
    s.prefill_resident = false;
    s.prefill_host_valid = true;
    if (s.trace) {
        s.list->EndQuery(s.ts_heap.Get(), D3D12_QUERY_TYPE_TIMESTAMP, 0);
    }
    ffn_prefill_record_locked(s, plan);
    const std::size_t x_bytes = plan.x_bytes;
    if (s.trace) {
        s.list->EndQuery(s.ts_heap.Get(), D3D12_QUERY_TYPE_TIMESTAMP, 1);
        s.list->ResolveQueryData(s.ts_heap.Get(), D3D12_QUERY_TYPE_TIMESTAMP, 0, 2,
                                 s.ts_read.Get(), 0);
    }
    s.list->Close();

    if (!execute_and_wait(s)) {
        return false;
    }

    void* mapped = nullptr;
    const D3D12_RANGE read_range{0, x_bytes};
    if (FAILED(s.yread->Map(0, &read_range, &mapped))) {
        return false;
    }
    {
        std::uint64_t dev = 0;
        accumulate_gpu_us(s, dev, 0, 1);
        note_dev(s, Comp::FfnFused, dev);
    }
    s.prefill_x_finite = copy_check_finite(static_cast<const float*>(mapped), out, x_bytes);
    const D3D12_RANGE written{0, 0};
    s.yread->Unmap(0, &written);
    s.stats.dispatches += 8;
    ++s.stats.batches;
    return true;
}

bool ffn_prefill_fused(const std::uint8_t* attn_out_w, const std::uint8_t* gate_w,
                       const std::uint8_t* up_w, const std::uint8_t* down_w,
                       const float* norm_weight, const float* x, const float* attn_out,
                       float* out, std::size_t tokens, std::size_t hidden,
                       std::size_t attn_width, std::size_t ffn_rows, float epsilon,
                       bool attn_on_device) noexcept {
    if (!attn_out_w || !gate_w || !up_w || !down_w || !norm_weight || !x ||
        (!attn_out && !attn_on_device) || !out) {
        return false;
    }
    State& s = state();
    std::lock_guard<std::mutex> lock(s.mutex);
    if (!init_locked(s)) {
        return false;
    }
    if (!ffn_prefill_fused_locked(s, attn_out_w, gate_w, up_w, down_w, norm_weight, x, attn_out,
                                  out, tokens, hidden, attn_width, ffn_rows, epsilon,
                                  attn_on_device)) {
        ++s.stats.fallbacks;
        return false;
    }
    return true;
}

bool prefill_x_finite() noexcept {
    State& s = state();
    std::lock_guard<std::mutex> lock(s.mutex);
    return s.prefill_x_finite;
}

// Starts a carried prefill list. Called by the runtime before its layer loop when
// ZEN_D3D12_PREFILL_ONE_SUBMIT=1; a no-op (false) when the mode is off, so callers do not
// branch on the environment themselves.
bool prefill_batch_begin() noexcept {
    State& s = state();
    std::lock_guard<std::mutex> lock(s.mutex);
    if (!init_locked(s)) return false;
    return prefill_batch_enabled();
}

// Executes whatever the carried list holds and brings the runtime's rows up to date. Safe
// with no batch open. Returns false only if the queue failed.
bool prefill_batch_flush() noexcept {
    State& s = state();
    std::lock_guard<std::mutex> lock(s.mutex);
    if (!init_locked(s)) return false;
    return prefill_residual_flush_locked(s);
}

bool prefill_residual_invalidate() noexcept {
    State& s = state();
    std::lock_guard<std::mutex> lock(s.mutex);
    s.prefill_resident = false;
    s.prefill_host_valid = true;
    return true;
}

}  // namespace zen::d3d12

#endif  // ZEN_HAS_D3D12
