// ZenInfer Direct3D 12 backend - device, weights and matrix kernels.
//
// This file replaces the RDNA4-shaped backend. The differences that matter:
//
//  * One shared root signature and no descriptor heaps. Every dispatch is 1
//    pipeline + 1 root signature + 16 constants + up to 8 root pointers.
//  * Weights are repacked once, on upload, into a layout that is 16-byte aligned
//    for every vendor: Q8_0 quants and scales in separate planes, K-quants padded
//    to a 4-byte block stride.
//  * When the adapter reports a GPU upload heap (ReBAR) or unified memory the
//    repacker writes straight into the memory the GPU reads. There is no staging
//    copy and no separate 1.3 GB host shadow of the model on this laptop.
//  * Kernels are wave-width agnostic: reductions go through shared memory, so the
//    same DXIL runs on an Intel Xe iGPU, an Arc dGPU, or an AMD/NVIDIA card.
#include "dx_backend_impl.h"

#include <zen/compute_pool.h>
#include <zen/dx_capabilities.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <thread>

#include "kDxMatVecQ8_cso.h"
#include "kDxMatMulQ8_cso.h"
#include "kDxRmsNorm_cso.h"
#include "kDxSiluMul_cso.h"
#include "kDxAddN_cso.h"
#include "kDxScale_cso.h"
#include "kDxRope_cso.h"
#include "kDxAttention_cso.h"
#include "kDxKvStore_cso.h"
#include "kDxKQuant_cso.h"

#if defined(ZEN_HAS_DSTORAGE)
namespace zen::d3d12 {
bool dstorage_compare_host_reads(const wchar_t*, std::uint64_t, std::uint64_t*, std::uint64_t*,
                                 std::uint64_t*) noexcept;
bool dstorage_read_upload_heap(void*, const wchar_t*, std::uint64_t, std::uint64_t*, std::uint64_t*,
                               std::uint64_t*) noexcept;
}  // namespace zen::d3d12
#endif

namespace zen::d3d12::impl {
namespace {

bool env_flag(const char* name, bool fallback) {
    const char* v = std::getenv(name);
    if (!v || !v[0]) return fallback;
    return v[0] != '0';
}

// Width of a Q8_0 block and the raw GGML block size it is decoded from.
constexpr std::size_t kQ8Elems = 32;
constexpr std::size_t kQ8RawBytes = 34;

std::size_t kquant_stride(Format f) {
    switch (f) {
        case Format::q4_k: return 144;
        case Format::q5_k: return 176;
        case Format::q6_k: return 216;  // 210 padded for 4-byte block loads
        case Format::q1_0: return 24;   // 18 padded
        default: return 0;
    }
}

std::size_t kquant_raw(Format f) {
    switch (f) {
        case Format::q4_k: return 144;
        case Format::q5_k: return 176;
        case Format::q6_k: return 210;
        case Format::q1_0: return 18;
        default: return 0;
    }
}

std::size_t kquant_block_cols(Format f) { return f == Format::q1_0 ? 128 : 256; }

float half_to_float(std::uint16_t h) {
    const std::uint32_t sign = static_cast<std::uint32_t>(h & 0x8000u) << 16;
    const std::uint32_t exp = (h >> 10) & 0x1Fu;
    const std::uint32_t mant = h & 0x3FFu;
    std::uint32_t bits = 0;
    if (exp == 0) {
        if (mant) {
            std::uint32_t m = mant;
            int e = -1;
            do {
                m <<= 1;
                ++e;
            } while ((m & 0x400u) == 0);
            bits = sign | (static_cast<std::uint32_t>(127 - 15 - e) << 23) | ((m & 0x3FFu) << 13);
        } else {
            bits = sign;
        }
    } else if (exp == 31) {
        bits = sign | 0x7F800000u | (mant << 13);
    } else {
        bits = sign | ((exp + 112u) << 23) | (mant << 13);
    }
    float f;
    std::memcpy(&f, &bits, sizeof(f));
    return f;
}

void repack_q8_rows(const std::uint8_t* w, std::size_t row_begin, std::size_t row_end,
                    std::size_t blocks, std::uint8_t* q_dst, float* s_dst) {
    for (std::size_t r = row_begin; r < row_end; ++r) {
        const std::uint8_t* src = w + r * blocks * kQ8RawBytes;
        std::uint8_t* qout = q_dst + r * blocks * kQ8Elems;
        float* sout = s_dst + r * blocks;
        for (std::size_t b = 0; b < blocks; ++b) {
            const std::uint8_t* block = src + b * kQ8RawBytes;
            sout[b] = half_to_float(static_cast<std::uint16_t>(block[0] | (block[1] << 8)));
            std::memcpy(qout + b * kQ8Elems, block + 2, kQ8Elems);
        }
    }
}

void repack_kquant_rows(const std::uint8_t* w, std::size_t row_begin, std::size_t row_end,
                        std::size_t blocks, std::size_t src_stride, std::size_t dst_stride,
                        std::uint8_t* dst) {
    for (std::size_t r = row_begin; r < row_end; ++r) {
        const std::uint8_t* src = w + r * blocks * src_stride;
        std::uint8_t* out = dst + r * blocks * dst_stride;
        for (std::size_t b = 0; b < blocks; ++b) {
            std::memcpy(out + b * dst_stride, src + b * src_stride, src_stride);
        }
    }
}

template <typename Fn>
void parallel_rows(std::size_t rows, Fn&& fn) {
    const unsigned hw = std::max(1u, std::thread::hardware_concurrency());
    const std::size_t workers = std::min<std::size_t>(hw, std::max<std::size_t>(1, rows / 32));
    if (workers <= 1) {
        fn(std::size_t(0), rows);
        return;
    }
    zen::ComputePool::instance().parallel_for(
        rows, static_cast<unsigned>(workers),
        [&](std::size_t begin, std::size_t end) { fn(begin, end); });
}

std::uint64_t weight_budget() {
    // The capability layer already applied the headroom and the user override.
    return dx::caps().weight_budget;
}

bool residency_would_exceed(std::uint64_t resident, std::uint64_t incoming,
                            std::uint64_t budget) {
    return resident + incoming > budget;
}

}  // namespace

std::uint64_t now_us() noexcept {
    using clock = std::chrono::steady_clock;
    static const auto origin = clock::now();
    return static_cast<std::uint64_t>(
        std::chrono::duration_cast<std::chrono::microseconds>(clock::now() - origin).count());
}

bool all_finite(const float* p, std::size_t n) noexcept {
    for (std::size_t i = 0; i < n; ++i) {
        if (!std::isfinite(p[i])) return false;
    }
    return true;
}

State& state() noexcept {
    static State s;
    return s;
}

bool env_lm_fuse_enabled() noexcept {
    static const bool enabled = env_flag("ZEN_D3D12_LMFUSE", true);
    return enabled;
}

bool reserve(State& s, int slot, std::uint64_t bytes) noexcept {
    if (slot < 0 || slot >= kSlotCount) return false;
    if (s.slots[slot].valid() && s.slot_cap[slot] >= bytes) return true;
    // Growing replaces the buffer: every producer rewrites its contents before
    // reading, so preserving the old bytes would only cost a copy. The new
    // allocation is committed *before* the old one is released: handing the
    // driver back an address range and immediately re-committing it at a larger
    // size trips a TDR on the Intel iGPU (observed as a hung rope dispatch).
    Buffer grown;
    if (!Core::get().create(bytes, true, grown, "stream")) return false;
    Core::get().flush();  // nothing may still read the old allocation
    s.slots[slot] = std::move(grown);
    s.slot_cap[slot] = bytes;
    return true;
}

bool run(State& s, ID3D12PipelineState* pso, const Params& p, unsigned gx, unsigned gy,
         unsigned gz, std::initializer_list<View> srvs,
         std::initializer_list<View> uavs) noexcept {
    if (!pso) return false;
    Core& core = Core::get();
    core.begin();
    D3D12_GPU_VIRTUAL_ADDRESS sva[dx::kMaxSrv]{};
    D3D12_GPU_VIRTUAL_ADDRESS uva[dx::kMaxUav]{};
    unsigned ns = 0, nu = 0;
    for (const View& v : srvs) {
        if (!v.buffer || !v.buffer->valid() || ns >= dx::kMaxSrv) return false;
        core.use(*v.buffer, false);
        sva[ns++] = v.buffer->gva + v.offset;
    }
    for (const View& v : uavs) {
        if (!v.buffer || !v.buffer->valid() || nu >= dx::kMaxUav) return false;
        core.use(*v.buffer, true);
        uva[nu++] = v.buffer->gva + v.offset;
    }
    (void)s;
    return core.dispatch_raw(pso, p, sva, ns, uva, nu, gx, gy, gz);
}

// --- PSOs -------------------------------------------------------------------
#define ZEN_PSO(fn, symbol)                                                     \
    ID3D12PipelineState* fn() noexcept {                                        \
        static ID3D12PipelineState* cached =                                     \
            dx::pipeline(zen_dx12_shaders::symbol,                              \
                         static_cast<std::size_t>(zen_dx12_shaders::symbol##Size), \
                         #symbol);                                              \
        return cached;                                                          \
    }

ZEN_PSO(pso_matvec_q8, kDxMatVecQ8)
ZEN_PSO(pso_matmul_q8, kDxMatMulQ8)
ZEN_PSO(pso_rmsnorm, kDxRmsNorm)
ZEN_PSO(pso_silu_mul, kDxSiluMul)
ZEN_PSO(pso_addn, kDxAddN)
ZEN_PSO(pso_scale, kDxScale)
ZEN_PSO(pso_rope, kDxRope)
ZEN_PSO(pso_attention, kDxAttention)
ZEN_PSO(pso_kv_store, kDxKvStore)
ZEN_PSO(pso_kquant, kDxKQuant)
#undef ZEN_PSO

// --- weights ----------------------------------------------------------------
Weight* ensure_weight(State& s, const std::uint8_t* weights, std::size_t rows,
                      std::size_t columns, Format format) noexcept {
    if (!weights || rows == 0 || columns == 0) return nullptr;

    auto it = s.weights.find(weights);
    if (it != s.weights.end() && it->second.rows == rows && it->second.columns == columns &&
        it->second.format == format) {
        return &it->second;
    }
    if (it != s.weights.end()) {
        // The caller's allocator handed this address to a different tensor. The
        // old residency is unreachable now and must go, or the new upload would
        // be dropped by the insert below and reads would keep the old bytes.
        Core::get().flush();
        s.weight_bytes -= std::min<std::uint64_t>(s.weight_bytes, it->second.buf.bytes);
        s.weights.erase(it);
    }

    const std::size_t block_cols = kquant_block_cols(format);
    if (format == Format::q8_0) {
        if (columns % kQ8Elems != 0) return nullptr;
    } else if (columns % block_cols != 0) {
        return nullptr;
    }
    const std::size_t blocks = format == Format::q8_0 ? columns / kQ8Elems
                                                      : columns / block_cols;

    std::uint64_t quant_bytes = 0;
    std::uint64_t total = 0;
    std::uint64_t scale_offset = 0;
    const std::size_t dst_stride = format == Format::q8_0 ? kQ8Elems : kquant_stride(format);
    const std::size_t src_stride = format == Format::q8_0 ? kQ8RawBytes : kquant_raw(format);

    if (format == Format::q8_0) {
        quant_bytes = static_cast<std::uint64_t>(rows) * blocks * kQ8Elems;
        scale_offset = dx::align_up(quant_bytes, 256);
        total = scale_offset + static_cast<std::uint64_t>(rows) * blocks * sizeof(float);
    } else {
        total = static_cast<std::uint64_t>(rows) * blocks * dst_stride;
    }

    // Admission. Residency is decided against the live budget, never the heap
    // size: a model admitted into memory another process is using gets paged
    // mid-token, which is slower than not uploading it at all.
    const std::uint64_t budget = weight_budget();
    if (budget && total > budget) {
        ++s.stats.residency_rejections;
        return nullptr;
    }
    if (budget && residency_would_exceed(s.weight_bytes, total, budget)) {
        if (s.trace) {
            std::printf("[d3d12] residency clear: model=%llu MB need=%llu MB budget=%llu MB\n",
                        static_cast<unsigned long long>(s.weight_bytes >> 20),
                        static_cast<unsigned long long>(total >> 20),
                        static_cast<unsigned long long>(budget >> 20));
            std::fflush(stdout);
        }
        // Nothing may reference these buffers on the GPU while they are freed.
        Core::get().flush();
        s.weights.clear();
        s.weight_bytes = 0;
        ++s.stats.residency_clears;
    }

    Weight entry;
    entry.rows = static_cast<std::uint32_t>(rows);
    entry.columns = static_cast<std::uint32_t>(columns);
    entry.blocks_per_row = static_cast<std::uint32_t>(blocks);
    entry.format = format;
    entry.scale_offset = scale_offset;

    const std::uint64_t start = now_us();
    if (!Core::get().create(total, true, entry.buf, "weights")) {
        if (s.trace) std::printf("[d3d12] weight upload failed (%llu MB)\n",
                                 static_cast<unsigned long long>(total >> 20));
        return nullptr;
    }
    s.stats.alloc_us += now_us() - start;

    const std::uint64_t repack_start = now_us();
    std::uint8_t* dst = static_cast<std::uint8_t*>(entry.buf.cpu);
    std::vector<std::uint8_t> staged;
    if (!dst) {
        // No CPU-visible heap: repack into host memory and let Core stage it.
        staged.resize(total);
        dst = staged.data();
    }

    if (format == Format::q8_0) {
        parallel_rows(rows, [&](std::size_t b, std::size_t e) {
            repack_q8_rows(weights, b, e, blocks, dst,
                           reinterpret_cast<float*>(dst + scale_offset));
        });
    } else {
        parallel_rows(rows, [&](std::size_t b, std::size_t e) {
            repack_kquant_rows(weights, b, e, blocks, src_stride, dst_stride, dst);
        });
    }
    s.stats.repack_us += now_us() - repack_start;

    if (!entry.buf.cpu) {
        const std::uint64_t transfer = now_us();
        if (!Core::get().write(entry.buf, 0, staged.data(), total)) return nullptr;
        s.stats.transfer_us += now_us() - transfer;
    }

    s.stats.upload_bytes += total;
    s.stats.upload_us += now_us() - start;
    s.weight_bytes += total;
    s.stats.weight_bytes = s.weight_bytes;

    auto inserted = s.weights.emplace(weights, std::move(entry));
    return &inserted.first->second;
}

void release_weight(State& s, const std::uint8_t* weights) noexcept {
    auto it = s.weights.find(weights);
    if (it == s.weights.end()) return;
    // The caller may free the host bytes immediately after this returns, so any
    // queued work touching the device copy has to retire first.
    Core::get().flush();
    s.weight_bytes -= std::min<std::uint64_t>(s.weight_bytes, it->second.buf.bytes);
    s.stats.weight_bytes = s.weight_bytes;
    s.weights.erase(it);
}

// --- matrix kernels ---------------------------------------------------------
namespace {
// The kernels address the weight stream with 32-bit byte offsets and a dispatch
// may carry at most 65535 groups per dimension, so an oversized shape has to be
// refused before any product is formed: uploading it would read past the end of
// the caller's tensor, and truncating an offset would index the wrong block.
bool shape_supported(std::size_t tokens, std::size_t rows, std::size_t columns,
                     std::size_t block_cols, std::size_t block_bytes,
                     std::size_t tokens_per_tile) noexcept {
    constexpr std::size_t kMaxBytes = 0xFFFFFFFFu;
    if (columns == 0 || columns % block_cols != 0) return false;
    const std::size_t blocks = columns / block_cols;
    if (rows > 65535u * 4u || tokens > 65535u * tokens_per_tile) return false;
    if (blocks > kMaxBytes / block_bytes) return false;
    if (rows > kMaxBytes / (blocks * block_bytes)) return false;
    if (columns > kMaxBytes / sizeof(float)) return false;
    if (rows > kMaxBytes / sizeof(float)) return false;
    if (tokens > kMaxBytes / (columns * sizeof(float))) return false;
    if (tokens > kMaxBytes / (rows * sizeof(float))) return false;
    return true;
}
}  // namespace

bool matmul_into(State& s, const std::uint8_t* weights, const float* input, float* output,
                 std::size_t tokens, std::size_t rows, std::size_t columns,
                 Format format) noexcept {
    const bool is_q8 = format == Format::q8_0;
    if (!shape_supported(tokens, rows, columns, is_q8 ? kQ8Elems : kquant_block_cols(format),
                         is_q8 ? kQ8RawBytes : kquant_raw(format), is_q8 ? 8u : 4u))
        return false;
    Weight* w = ensure_weight(s, weights, rows, columns, format);
    if (!w) return false;

    const std::uint64_t x_bytes = static_cast<std::uint64_t>(tokens) * columns * sizeof(float);
    const std::uint64_t y_bytes = static_cast<std::uint64_t>(tokens) * rows * sizeof(float);
    if (!reserve(s, kX, x_bytes) || !reserve(s, kY, y_bytes)) return false;
    if (!Core::get().write(s.slots[kX], 0, input, x_bytes)) return false;

    Params p;
    p.set_u32(0, static_cast<std::uint32_t>(rows));
    p.set_u32(1, w->blocks_per_row);
    p.set_u32(2, static_cast<std::uint32_t>(tokens));
    // The kernel's mode is its own numbering (0 Q4_K, 1 Q5_K, 2 Q6_K, 3 Q1_0),
    // not the Format enum, which reserves 0 for Q8_0.
    const std::uint32_t mode = format == Format::q4_k   ? 0u
                               : format == Format::q5_k ? 1u
                               : format == Format::q6_k ? 2u
                                                        : 3u;
    p.set_u32(3, mode);

    ID3D12PipelineState* pso = nullptr;
    unsigned gx = 0, gy = 1, gz = 1;
    if (is_q8 && tokens == 1) {
        pso = pso_matvec_q8();
        gx = static_cast<unsigned>((rows + 7) / 8);
    } else if (is_q8) {
        pso = pso_matmul_q8();
        gx = static_cast<unsigned>((rows + 7) / 8);
        gy = static_cast<unsigned>((tokens + 7) / 8);
    } else {
        pso = pso_kquant();
        gx = static_cast<unsigned>((rows + 7) / 8);
        gy = static_cast<unsigned>((tokens + 3) / 4);
    }
    if (!pso) return false;

    if (is_q8) {
        if (!run(s, pso, p, gx, gy, gz,
                 {{&w->buf, 0},
                  {&w->buf, w->scale_offset},
                  {&s.slots[kX], 0}},
                 {{&s.slots[kY], 0}}))
            return false;
    } else {
        if (!run(s, pso, p, gx, gy, gz, {{&w->buf, 0}, {&s.slots[kX], 0}},
                 {{&s.slots[kY], 0}}))
            return false;
    }
    ++s.stats.batches;
    if (!Core::get().read(s.slots[kY], 0, output, y_bytes)) return false;
    if (s.trace) {
        s.stats.prep_us += 0;
    }
    return true;
}

}  // namespace zen::d3d12::impl

// ============================================================================
// Public API
// ============================================================================
namespace zen::d3d12 {
namespace {

bool backend_disabled_by_env_impl() {
    const char* backend = std::getenv("ZEN_BACKEND");
    if (backend && (std::strcmp(backend, "cpu") == 0 || std::strcmp(backend, "none") == 0))
        return true;
    const char* flag = std::getenv("ZEN_D3D12");
    if (flag && flag[0] == '0') return true;
    return false;
}

}  // namespace

namespace impl {

bool init_locked(State& s) noexcept {
    if (s.attempted) return s.ok;
    s.attempted = true;
    if (backend_disabled_by_env_impl()) return false;

    s.trace = [] {
        const char* v = std::getenv("ZEN_D3D12_TRACE");
        return v && v[0] && v[0] != '0';
    }();

    if (!dx::Core::get().init()) return false;

    const dx::Caps& c = dx::caps();
    s.info.dedicated_vram = c.adapter.dedicated_vram;
    s.info.shared_memory = c.adapter.shared_memory;
    s.info.feature_level = c.adapter.feature_level;
    s.info.gpu_upload_heap_supported = c.gpu_upload_heap;
    s.info.agility_sdk_version = agility_version();
    s.info.local_budget = c.adapter.local_budget;
    s.info.local_usage = c.adapter.local_usage;
    std::snprintf(s.info.name, sizeof(s.info.name), "%s", c.adapter.name);

    s.ok = true;
    if (s.trace) {
        std::printf("[d3d12] %s | %s | zero-copy=%s\n", c.adapter.name,
                    dx::tier_name(c.tier), dx::zero_copy_memory() ? "yes" : "no");
        std::fflush(stdout);
    }
    return s.ok;
}

}  // namespace impl

bool init() noexcept {
    auto& s = impl::state();
    std::lock_guard<std::mutex> lock(s.mu);
    return impl::init_locked(s);
}

bool enabled() noexcept { return init(); }

void shutdown() noexcept {
    auto& s = impl::state();
    std::lock_guard<std::mutex> lock(s.mu);
    dx::Core::get().shutdown();
    s.weights.clear();
    for (auto& b : s.slots) b.reset();
    std::fill(std::begin(s.slot_cap), std::end(s.slot_cap), 0);
    s.kv_shape.store(0);
    s.weight_bytes = 0;
    s.ok = false;
    s.attempted = false;
    s.prefill_open = false;
    s.residual_resident = false;
}

const AdapterInfo* info() noexcept {
    auto& s = impl::state();
    if (!s.ok) return nullptr;
    return &s.info;
}

const Stats& stats() noexcept {
    auto& s = impl::state();
    // The core owns the live dispatch/submit counters, and callers read them to
    // prove work reached the GPU instead of falling back to the host, so mirror
    // them here rather than updating a copy on every dispatch.
    const dx::Core& core = dx::Core::get();
    s.stats.dispatches = core.dispatches;
    s.stats.submits = core.submits;
    return s.stats;
}

void trace_report() {
    auto& s = impl::state();
    if (!s.trace) {
        std::printf("[d3d12] trace off (ZEN_D3D12_TRACE=1 enables it)\n");
        return;
    }
    const dx::Core& core = dx::Core::get();
    std::printf("d3d12 trace\n");
    std::printf("  device        : %s\n", s.info.name);
    std::printf("  dispatches    : %llu in %llu submits, %llu fence waits\n",
                static_cast<unsigned long long>(core.dispatches),
                static_cast<unsigned long long>(core.submits),
                static_cast<unsigned long long>(core.waits));
    std::printf("  fence wait    : %llu us\n",
                static_cast<unsigned long long>(core.fence_us));
    std::printf("  uploaded      : %llu MB (%llu MB zero-copy, %llu MB staged)\n",
                static_cast<unsigned long long>(core.upload_bytes >> 20),
                static_cast<unsigned long long>(core.zero_copy_bytes >> 20),
                static_cast<unsigned long long>(core.staged_bytes >> 20));
    std::printf("  read back     : %llu MB\n",
                static_cast<unsigned long long>(core.readback_bytes >> 20));
    std::printf("  weights       : %llu MB resident\n",
                static_cast<unsigned long long>(s.weight_bytes >> 20));
    std::printf("  repack        : %llu us\n",
                static_cast<unsigned long long>(s.stats.repack_us));
    std::fflush(stdout);
}

// --- Q8_0 -------------------------------------------------------------------
void release_q8_0_weights(const std::uint8_t* weights) noexcept {
    auto& s = impl::state();
    std::lock_guard<std::mutex> lock(s.mu);
    impl::release_weight(s, weights);
}

void release_kquant_weights(const std::uint8_t* weights) noexcept {
    release_q8_0_weights(weights);
}

bool has_weight_upload(const std::uint8_t* weights) noexcept {
    auto& s = impl::state();
    std::lock_guard<std::mutex> lock(s.mu);
    return s.weights.find(weights) != s.weights.end();
}

bool gemv_q8_0(const std::uint8_t* weights, const float* x, float* y, std::size_t rows,
               std::size_t columns) noexcept {
    return gemm_q8_0(weights, x, y, 1, rows, columns);
}

bool gemm_q8_0(const std::uint8_t* weights, const float* input, float* output,
               std::size_t tokens, std::size_t rows, std::size_t columns) noexcept {
    auto& s = impl::state();
    std::lock_guard<std::mutex> lock(s.mu);
    if (!impl::init_locked(s)) return false;
    if (tokens == 0 || rows == 0 || columns == 0) return false;
    return impl::matmul_into(s, weights, input, output, tokens, rows, columns,
                             impl::Format::q8_0);
}

bool gemm_q8_0_batch(const float* x, const GemmTask* tasks, std::size_t count,
                     std::size_t tokens, std::size_t columns) noexcept {
    auto& s = impl::state();
    std::lock_guard<std::mutex> lock(s.mu);
    if (!impl::init_locked(s)) return false;
    if (!x || !tasks || count == 0 || count > kMaxBatch) return false;

    // One staging write, one list, one fence: everything the old per-task path
    // paid per call is now paid once for the group.
    const std::uint64_t x_bytes = static_cast<std::uint64_t>(tokens) * columns * sizeof(float);
    if (!impl::reserve(s, impl::kX, x_bytes)) return false;
    if (!dx::Core::get().write(s.slots[impl::kX], 0, x, x_bytes)) return false;

    std::uint64_t y_offsets[kMaxBatch]{};
    std::uint64_t y_total = 0;
    for (std::size_t i = 0; i < count; ++i) {
        if (!tasks[i].weights || tasks[i].rows == 0) return false;
        y_offsets[i] = y_total;
        y_total = dx::align_up(y_total + static_cast<std::uint64_t>(tokens) * tasks[i].rows * 4,
                               256);
    }
    if (!impl::reserve(s, impl::kY, y_total)) return false;

    for (std::size_t i = 0; i < count; ++i) {
        impl::Weight* w = impl::ensure_weight(s, tasks[i].weights, tasks[i].rows, columns,
                                             impl::Format::q8_0);
        if (!w) return false;
        impl::Params p;
        p.set_u32(0, static_cast<std::uint32_t>(tasks[i].rows));
        p.set_u32(1, w->blocks_per_row);
        p.set_u32(2, static_cast<std::uint32_t>(tokens));
        ID3D12PipelineState* pso = (tokens == 1) ? impl::pso_matvec_q8() : impl::pso_matmul_q8();
        if (!pso) return false;
        const unsigned gx = static_cast<unsigned>((tasks[i].rows + 7) / 8);
        const unsigned gy = static_cast<unsigned>((tokens + 7) / 8);
        if (!impl::run(s, pso, p, gx, gy, 1,
                       {{&w->buf, 0}, {&w->buf, w->scale_offset}, {&s.slots[impl::kX], 0}},
                       {{&s.slots[impl::kY], y_offsets[i]}}))
            return false;
    }
    if (!dx::Core::get().flush()) return false;
    for (std::size_t i = 0; i < count; ++i) {
        const std::uint64_t bytes = static_cast<std::uint64_t>(tokens) * tasks[i].rows * 4;
        if (!dx::Core::get().read(s.slots[impl::kY], y_offsets[i], tasks[i].y, bytes))
            return false;
    }
    ++s.stats.batches;
    return true;
}

bool gemv_q8_0_batch(const float* x, const GemvTask* tasks, std::size_t count) noexcept {
    auto& s = impl::state();
    std::lock_guard<std::mutex> lock(s.mu);
    if (!impl::init_locked(s)) return false;
    if (!x || !tasks || count == 0 || count > kMaxBatch) return false;

    // The matvecs in a group read the same input vector but different tensors, so
    // the input is staged once and each result is copied back individually.
    std::size_t columns = tasks[0].columns;
    for (std::size_t i = 1; i < count; ++i) {
        if (tasks[i].columns != columns) return false;
    }
    const std::uint64_t x_bytes = static_cast<std::uint64_t>(columns) * sizeof(float);
    if (!impl::reserve(s, impl::kX, x_bytes)) return false;
    if (!dx::Core::get().write(s.slots[impl::kX], 0, x, x_bytes)) return false;

    std::uint64_t offsets[kMaxBatch]{};
    std::uint64_t total = 0;
    for (std::size_t i = 0; i < count; ++i) {
        offsets[i] = total;
        total = dx::align_up(total + static_cast<std::uint64_t>(tasks[i].rows) * 4, 256);
    }
    if (!impl::reserve(s, impl::kY, total)) return false;

    for (std::size_t i = 0; i < count; ++i) {
        impl::Weight* w = impl::ensure_weight(s, tasks[i].weights, tasks[i].rows,
                                              tasks[i].columns, impl::Format::q8_0);
        if (!w) return false;
        impl::Params p;
        p.set_u32(0, static_cast<std::uint32_t>(tasks[i].rows));
        p.set_u32(1, w->blocks_per_row);
        p.set_u32(2, 1);
        ID3D12PipelineState* pso = impl::pso_matvec_q8();
        if (!pso) return false;
        impl::View xview{&s.slots[impl::kX], 0};
        if (tasks[i].x) {
            // Per-task input: stage it into an offset of the scratch slot.
            const std::uint64_t off = total;
            total = dx::align_up(total + x_bytes, 256);
            if (!impl::reserve(s, impl::kScratch, total)) return false;
            if (!dx::Core::get().write(s.slots[impl::kScratch], off, tasks[i].x, x_bytes))
                return false;
            xview = {&s.slots[impl::kScratch], off};
        }
        if (!impl::run(s, pso, p, static_cast<unsigned>((tasks[i].rows + 7) / 8), 1, 1,
                       {{&w->buf, 0}, {&w->buf, w->scale_offset}, xview},
                       {{&s.slots[impl::kY], offsets[i]}}))
            return false;
    }
    if (!dx::Core::get().flush()) return false;
    for (std::size_t i = 0; i < count; ++i) {
        if (!dx::Core::get().read(s.slots[impl::kY], offsets[i], tasks[i].y,
                                  static_cast<std::uint64_t>(tasks[i].rows) * 4))
            return false;
    }
    ++s.stats.batches;
    return true;
}

bool gemv_q8_0_batched(const std::uint8_t* weights, const float* x, float* y, std::size_t batch,
                       std::size_t rows, std::size_t columns) noexcept {
    if (batch < 1 || batch > 16) return false;
    // The dedicated batched kernel measured slower than independent streams on
    // every device available here; run them and keep one implementation.
    for (std::size_t b = 0; b < batch; ++b) {
        if (!gemm_q8_0(weights, x + b * columns, y + b * rows, 1, rows, columns)) return false;
    }
    return true;
}

bool gemm_q8_0_timed(const std::uint8_t* weights, const float* input, float* output,
                     std::size_t tokens, std::size_t rows, std::size_t columns,
                     std::size_t reps, GemmTiming* timing) noexcept {
    auto& s = impl::state();
    if (timing) *timing = GemmTiming{};
    std::lock_guard<std::mutex> lock(s.mu);
    if (!impl::init_locked(s)) return false;

    impl::Weight* w = impl::ensure_weight(s, weights, rows, columns, impl::Format::q8_0);
    if (!w) return false;
    const std::uint64_t x_bytes = static_cast<std::uint64_t>(tokens) * columns * 4;
    const std::uint64_t y_bytes = static_cast<std::uint64_t>(tokens) * rows * 4;
    if (!impl::reserve(s, impl::kX, x_bytes) || !impl::reserve(s, impl::kY, y_bytes))
        return false;
    if (!dx::Core::get().write(s.slots[impl::kX], 0, input, x_bytes)) return false;

    impl::Params p;
    p.set_u32(0, static_cast<std::uint32_t>(rows));
    p.set_u32(1, w->blocks_per_row);
    p.set_u32(2, static_cast<std::uint32_t>(tokens));
    ID3D12PipelineState* pso = (tokens == 1) ? impl::pso_matvec_q8() : impl::pso_matmul_q8();
    if (!pso) return false;
    const unsigned gx = static_cast<unsigned>((rows + 7) / 8);
    const unsigned gy = tokens == 1 ? 1u : static_cast<unsigned>((tokens + 7) / 8);

    const std::size_t loops = std::max<std::size_t>(reps, 1);
    const std::uint64_t t0 = impl::now_us();
    for (std::size_t i = 0; i < loops; ++i) {
        if (!impl::run(s, pso, p, gx, gy, 1,
                       {{&w->buf, 0}, {&w->buf, w->scale_offset}, {&s.slots[impl::kX], 0}},
                       {{&s.slots[impl::kY], 0}}))
            return false;
    }
    const std::uint64_t exec_start = impl::now_us();
    if (!dx::Core::get().flush()) return false;
    const std::uint64_t exec_us = impl::now_us() - exec_start;
    const std::uint64_t copy_start = impl::now_us();
    if (!dx::Core::get().read(s.slots[impl::kY], 0, output, y_bytes)) return false;
    const std::uint64_t copy_us = impl::now_us() - copy_start;
    (void)t0;
    if (timing) {
        timing->dispatch_us = static_cast<double>(exec_us) / static_cast<double>(loops);
        timing->copy_us = static_cast<double>(copy_us);
        timing->samples = static_cast<unsigned>(loops);
    }
    return true;
}

// --- K-quants ---------------------------------------------------------------
namespace {
bool gemm_format(const std::uint8_t* weights, const float* input, float* output,
                 std::size_t tokens, std::size_t rows, std::size_t columns,
                 impl::Format format) noexcept {
    auto& s = impl::state();
    std::lock_guard<std::mutex> lock(s.mu);
    if (!impl::init_locked(s)) return false;
    if (!weights || !input || !output || tokens == 0 || rows == 0 || columns == 0) return false;
    return impl::matmul_into(s, weights, input, output, tokens, rows, columns, format);
}
}  // namespace

bool gemm_kquant(const std::uint8_t* weights, const float* input, float* output,
                 std::size_t tokens, std::size_t rows, std::size_t columns, bool q5) noexcept {
    return gemm_format(weights, input, output, tokens, rows, columns,
                       q5 ? impl::Format::q5_k : impl::Format::q4_k);
}

bool gemm_q4k(const std::uint8_t* weights, const float* input, float* output,
              std::size_t tokens, std::size_t rows, std::size_t columns) noexcept {
    return gemm_format(weights, input, output, tokens, rows, columns, impl::Format::q4_k);
}

bool gemm_q6_k(const std::uint8_t* weights, const float* input, float* output,
               std::size_t tokens, std::size_t rows, std::size_t columns) noexcept {
    return gemm_format(weights, input, output, tokens, rows, columns, impl::Format::q6_k);
}

bool gemm_q1_0(const std::uint8_t* weights, const float* input, float* output,
               std::size_t tokens, std::size_t rows, std::size_t columns) noexcept {
    return gemm_format(weights, input, output, tokens, rows, columns, impl::Format::q1_0);
}

// --- element-wise -----------------------------------------------------------
bool rms_norm(const float* x, const float* weight, float* y, std::size_t rows,
              std::size_t columns, float epsilon) noexcept {
    auto& s = impl::state();
    std::lock_guard<std::mutex> lock(s.mu);
    if (!impl::init_locked(s)) return false;
    if (!x || !weight || !y || rows == 0 || columns == 0) return false;

    const std::uint64_t bytes = static_cast<std::uint64_t>(rows) * columns * 4;
    const bool dbg = std::getenv("ZEN_DX_DEBUG") != nullptr;
    if (!impl::reserve(s, impl::kX, bytes) || !impl::reserve(s, impl::kY, bytes) ||
        !impl::reserve(s, impl::kAux, static_cast<std::uint64_t>(columns) * 4)) {
        if (dbg) std::printf("[rms] reserve failed\n");
        return false;
    }
    if (!dx::Core::get().write(s.slots[impl::kX], 0, x, bytes)) {
        if (dbg) std::printf("[rms] write x failed\n");
        return false;
    }
    if (!dx::Core::get().write(s.slots[impl::kAux], 0, weight,
                               static_cast<std::uint64_t>(columns) * 4)) {
        if (dbg) std::printf("[rms] write w failed\n");
        return false;
    }

    impl::Params p;
    p.set_u32(0, static_cast<std::uint32_t>(rows));
    p.set_u32(1, static_cast<std::uint32_t>(columns));
    p.set_f32(4, epsilon);
    if (!impl::run(s, impl::pso_rmsnorm(), p, static_cast<unsigned>(rows), 1, 1,
                   {{&s.slots[impl::kX], 0}, {&s.slots[impl::kAux], 0}},
                   {{&s.slots[impl::kY], 0}})) {
        if (dbg) std::printf("[rms] dispatch failed\n");
        return false;
    }
    if (!dx::Core::get().flush()) {
        if (dbg) std::printf("[rms] flush failed\n");
        return false;
    }
    const bool ok = dx::Core::get().read(s.slots[impl::kY], 0, y, bytes);
    if (dbg) std::printf("[rms] rows=%zu cols=%zu ok=%d y0=%g y364=%g\n", rows, columns,
                         int(ok), static_cast<double>(y[0]),
                         columns > 364 ? static_cast<double>(y[364]) : 0.0);
    return ok;
}

bool silu_mul(const float* gate, const float* up, float* out, std::size_t count) noexcept {
    auto& s = impl::state();
    std::lock_guard<std::mutex> lock(s.mu);
    if (!impl::init_locked(s)) return false;
    const std::uint64_t bytes = static_cast<std::uint64_t>(count) * 4;
    if (!impl::reserve(s, impl::kX, bytes) || !impl::reserve(s, impl::kAux, bytes) ||
        !impl::reserve(s, impl::kY, bytes))
        return false;
    if (!dx::Core::get().write(s.slots[impl::kX], 0, gate, bytes)) return false;
    if (!dx::Core::get().write(s.slots[impl::kAux], 0, up, bytes)) return false;
    impl::Params p;
    p.set_u32(0, static_cast<std::uint32_t>(count));
    const unsigned gx = std::min<unsigned>(
        65535u, static_cast<unsigned>((count + 255) / 256));
    if (!impl::run(s, impl::pso_silu_mul(), p, gx, 1, 1,
                   {{&s.slots[impl::kX], 0}, {&s.slots[impl::kAux], 0}},
                   {{&s.slots[impl::kY], 0}}))
        return false;
    return dx::Core::get().read(s.slots[impl::kY], 0, out, bytes);
}

bool residual_add(const float* a, const float* b, float* out, std::size_t count) noexcept {
    auto& s = impl::state();
    std::lock_guard<std::mutex> lock(s.mu);
    if (!impl::init_locked(s)) return false;
    const std::uint64_t bytes = static_cast<std::uint64_t>(count) * 4;
    if (!impl::reserve(s, impl::kX, bytes) || !impl::reserve(s, impl::kAux, bytes) ||
        !impl::reserve(s, impl::kY, bytes))
        return false;
    if (!dx::Core::get().write(s.slots[impl::kX], 0, a, bytes)) return false;
    if (!dx::Core::get().write(s.slots[impl::kAux], 0, b, bytes)) return false;
    impl::Params p;
    p.set_u32(0, static_cast<std::uint32_t>(count));
    const unsigned gx = std::min<unsigned>(65535u, static_cast<unsigned>((count + 255) / 256));
    if (!impl::run(s, impl::pso_addn(), p, gx, 1, 1,
                   {{&s.slots[impl::kX], 0}, {&s.slots[impl::kAux], 0}},
                   {{&s.slots[impl::kY], 0}}))
        return false;
    return dx::Core::get().read(s.slots[impl::kY], 0, out, bytes);
}

// --- DirectStorage measurements --------------------------------------------
bool measure_dstorage_host_file(const wchar_t* path, std::uint64_t file_bytes) noexcept {
#if defined(ZEN_HAS_DSTORAGE)
    auto& s = impl::state();
    std::lock_guard<std::mutex> lock(s.mu);
    if (!impl::init_locked(s)) return false;
    std::uint64_t mmap_us = 0, ds_us = 0, failures = 0;
    const bool ok = dstorage_compare_host_reads(path, file_bytes, &mmap_us, &ds_us, &failures);
    s.stats.mmap_read_us = mmap_us;
    s.stats.dstorage_host_read_us = ds_us;
    s.stats.dstorage_compare_bytes = file_bytes;
    s.stats.dstorage_compare_failures = failures;
    return ok;
#else
    (void)path;
    (void)file_bytes;
    return false;
#endif
}

bool measure_dstorage_upload(const wchar_t* path, std::uint64_t file_bytes) noexcept {
#if defined(ZEN_HAS_DSTORAGE)
    auto& s = impl::state();
    std::lock_guard<std::mutex> lock(s.mu);
    if (!impl::init_locked(s)) return false;
    if (!dx::zero_copy_memory()) return false;
    dx::Buffer dst;
    if (!dx::Core::get().create(file_bytes, true, dst, "ds-upload") || !dst.cpu) return false;
    std::uint64_t first_us = 0, warm_us = 0, failures = 0;
    const bool ok = dstorage_read_upload_heap(dst.cpu, path, file_bytes, &first_us, &warm_us,
                                              &failures);
    s.stats.dstorage_upload_bytes = file_bytes;
    s.stats.dstorage_upload_us = first_us;
    s.stats.dstorage_upload_warm_us = warm_us;
    s.stats.dstorage_upload_failures = failures;
    return ok;
#else
    (void)path;
    (void)file_bytes;
    return false;
#endif
}

}  // namespace zen::d3d12
