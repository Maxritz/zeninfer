#pragma once
// Shared state for the new Direct3D 12 backend.
//
// Everything is owned by one State: the device core, the weight cache, the
// activation streams and the KV cache. Two translation units implement the public
// API against it (d3d12_backend.cpp for the matrix/element-wise path,
// d3d12_ops.cpp for rope, KV cache, attention and the fused decode/prefill
// pipelines), so the state and its helpers live here rather than in either one.
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <mutex>
#include <unordered_map>
#include <vector>

#include "dx_core.h"
#include "zen/d3d12_backend.h"

namespace zen::d3d12::impl {

using zen::dx::Buffer;
using zen::dx::Core;
using zen::dx::Params;

enum class Format : std::uint32_t {
    q8_0 = 0,
    q4_k = 1,
    q5_k = 2,
    q6_k = 3,
    q1_0 = 4,
};

struct Weight {
    Buffer buf;
    std::uint32_t rows{};
    std::uint32_t columns{};
    std::uint32_t blocks_per_row{};
    Format format{Format::q8_0};
    // Q8_0 keeps quants and scales in one buffer with the scale plane at this
    // offset; every other format is a single padded block stream.
    std::uint64_t scale_offset{};
};

// Stream buffers are grown on demand and reused; the slot ids keep the call
// sites readable.
enum Slot : int {
    kX = 0,        // staged activations [tokens x columns]
    kY = 1,        // results, read back by the host
    kScratch = 2,  // fused intermediates (norms, gate/up, attention output)
    kAux = 3,      // second operand (weights of a norm, cos/sin tables, up)
    kKvK = 4,
    kKvV = 5,
    kQ = 6,        // device-resident query/attention tiles
    kScores = 7,
    kSlotCount = 8,
};

struct State {
    std::mutex mu;
    bool attempted{};
    bool ok{};
    bool trace{};

    AdapterInfo info{};
    Stats stats{};

    Buffer slots[kSlotCount];
    std::uint64_t slot_cap[kSlotCount]{};

    std::unordered_map<const void*, Weight> weights;
    std::uint64_t weight_bytes{};

    // KV cache shape. kv_shape is a single word so kv_cache_ready can be read
    // without taking the mutex.
    std::atomic<std::uint64_t> kv_shape{0};
    std::size_t kv_layers{};
    std::size_t kv_context{};
    std::size_t kv_heads{};
    std::size_t kv_head_dim{};

    bool prefill_open{};
    bool prefill_finite{true};
    bool residual_resident{};
};

State& state() noexcept;

// Initialises the core + weight budget once. Caller must hold State::mu.
bool init_locked(State& s) noexcept;

bool kv_configure_locked(State& s, std::size_t layers, std::size_t context,
                         std::size_t kv_heads, std::size_t head_dim) noexcept;
bool kv_ready_locked(State& s, std::size_t layers, std::size_t kv_heads,
                     std::size_t head_dim) noexcept;

// Must hold State::mu.
bool reserve(State& s, int slot, std::uint64_t bytes) noexcept;

// Uploads (or finds) a weight tensor. The host pointer is the key: the caller
// owns the lifetime and must call release_* before reusing the address.
Weight* ensure_weight(State& s, const std::uint8_t* weights, std::size_t rows,
                      std::size_t columns, Format format) noexcept;

void release_weight(State& s, const std::uint8_t* weights) noexcept;

// A view into a slot at a byte offset, for kernels that need a per-layer base.
struct View {
    Buffer* buffer;
    std::uint64_t offset;
};

// Records one dispatch. Transitions are handled per underlying resource.
bool run(State& s, ID3D12PipelineState* pso, const Params& p, unsigned gx, unsigned gy,
         unsigned gz, std::initializer_list<View> srvs,
         std::initializer_list<View> uavs) noexcept;

// PSOs, built once from the embedded DXIL blobs.
ID3D12PipelineState* pso_matvec_q8() noexcept;
ID3D12PipelineState* pso_matmul_q8() noexcept;
ID3D12PipelineState* pso_rmsnorm() noexcept;
ID3D12PipelineState* pso_silu_mul() noexcept;
ID3D12PipelineState* pso_addn() noexcept;
ID3D12PipelineState* pso_scale() noexcept;
ID3D12PipelineState* pso_rope() noexcept;
ID3D12PipelineState* pso_attention() noexcept;
ID3D12PipelineState* pso_kv_store() noexcept;
ID3D12PipelineState* pso_kquant() noexcept;

// Shared helper: stage `count` floats into `slot` and dispatch a matvec/matmul of
// `weight` against them.
bool matmul_into(State& s, const std::uint8_t* weights, const float* input, float* output,
                 std::size_t tokens, std::size_t rows, std::size_t columns,
                 Format format) noexcept;

// Non-finite scan of a host block; used by prefill_x_finite's bookkeeping.
bool all_finite(const float* p, std::size_t n) noexcept;

std::uint64_t now_us() noexcept;

// ZEN_D3D12_LMFUSE=0 disables folding the final norm + vocab projection into the
// pipeline's submission.
bool env_lm_fuse_enabled() noexcept;

}  // namespace zen::d3d12::impl
