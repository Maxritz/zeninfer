#pragma once
// New Direct3D 12 backend core.
//
// Design goals, in the order they shaped the code:
//   1. No per-op round trip. One command list is filled by many dispatches and
//      submitted with a single fence wait, so a layer costs one wait, not fifteen.
//   2. No staging copy where the device allows one. When the adapter reports
//      GPU-visible heaps (ReBAR dGPU, or a UMA iGPU), weights and activations are
//      written straight into memory the GPU reads, and read back by mapping.
//   3. No vendor assumptions. Wave width, int8 dot support and memory topology are
//      read from zen::dx::caps() and drive kernel selection here.
//   4. No descriptor heaps on the hot path. A compact root signature (16 root
//      constants + 4 root SRV + 4 root UAV) is bound per dispatch.
#include <cstddef>
#include <cstdint>
#include <array>
#include <cstring>
#include <initializer_list>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include <wrl/client.h>
#include <d3d12.h>

#include "zen/dx_capabilities.h"

namespace zen::dx {

using Microsoft::WRL::ComPtr;

// A GPU buffer plus, when the heap allows it, its host-visible mapping.
struct Buffer {
    ComPtr<ID3D12Resource> resource;
    D3D12_GPU_VIRTUAL_ADDRESS gva{};
    void* cpu{};
    std::uint64_t bytes{};
    bool cpu_visible{};
    // True for GPU upload heap (ReBAR) resources: CPU-writable, GPU-local, and
    // pinned in GENERIC_READ by the runtime, so they are never transitioned.
    bool zero_copy{};

    bool valid() const noexcept { return resource != nullptr; }
    void reset() noexcept {
        resource.Reset();
        gva = 0;
        cpu = nullptr;
        bytes = 0;
        cpu_visible = false;
        zero_copy = false;
    }
};

// 16 root constants, the only parameter block every kernel takes.
struct Params {
    std::array<std::uint32_t, 16> u{};

    void set_u32(unsigned i, std::uint32_t v) noexcept { u[i] = v; }
    void set_i32(unsigned i, std::int32_t v) noexcept {
        u[i] = static_cast<std::uint32_t>(v);
    }
    void set_f32(unsigned i, float v) noexcept {
        std::uint32_t bits;
        static_assert(sizeof(bits) == sizeof(v), "float size");
        std::memcpy(&bits, &v, sizeof(bits));
        u[i] = bits;
    }
    void set_u64(unsigned i, std::uint64_t v) noexcept {
        u[i] = static_cast<std::uint32_t>(v);
        u[i + 1] = static_cast<std::uint32_t>(v >> 32);
    }
};

constexpr unsigned kMaxSrv = 4;
constexpr unsigned kMaxUav = 4;

class Core {
public:
    static Core& get() noexcept;

    bool init() noexcept;
    void shutdown() noexcept;
    bool ready() const noexcept;

    ID3D12Device* device() const noexcept { return device_.Get(); }
    ID3D12CommandQueue* queue() const noexcept { return queue_.Get(); }

    // --- memory -------------------------------------------------------------
    bool create(std::uint64_t bytes, bool want_cpu, Buffer& out,
                const char* tag = nullptr) noexcept;
    bool write(Buffer& dst, std::uint64_t offset, const void* src,
               std::uint64_t bytes) noexcept;
    bool read(Buffer& src, std::uint64_t offset, void* dst, std::uint64_t bytes) noexcept;

    // --- submission ---------------------------------------------------------
    void begin() noexcept;
    // Transitions each bound buffer to the state its role needs (skipped for
    // GPU upload heap resources, which the runtime pins in GENERIC_READ).
    void use(Buffer& buffer, bool uav) noexcept;
    bool dispatch(ID3D12PipelineState* pso, const Params& p, unsigned gx, unsigned gy,
                  unsigned gz, std::initializer_list<Buffer*> srvs,
                  std::initializer_list<Buffer*> uavs) noexcept;
    // Dispatch with explicit virtual addresses, for buffers created elsewhere.
    bool dispatch_raw(ID3D12PipelineState* pso, const Params& p,
                      const D3D12_GPU_VIRTUAL_ADDRESS* srvs, unsigned n_srvs,
                      const D3D12_GPU_VIRTUAL_ADDRESS* uavs, unsigned n_uavs, unsigned gx,
                      unsigned gy, unsigned gz) noexcept;

    // Builds a compute PSO against the shared root signature.
    bool create_pso(const D3D12_COMPUTE_PIPELINE_STATE_DESC& desc,
                    ID3D12PipelineState** out) noexcept;
    bool close_and_execute() noexcept;
    bool wait() noexcept;
    bool flush() noexcept { return close_and_execute() && wait(); }

    void uav_barrier(ID3D12Resource* resource) noexcept;
    void transition(ID3D12Resource* resource, D3D12_RESOURCE_STATES before,
                    D3D12_RESOURCE_STATES after) noexcept;
    void copy(ID3D12Resource* dst, std::uint64_t dst_off, ID3D12Resource* src,
              std::uint64_t src_off, std::uint64_t bytes) noexcept;

    bool recording() const noexcept { return recording_; }

    // --- stats --------------------------------------------------------------
    std::uint64_t dispatches{};
    std::uint64_t submits{};
    std::uint64_t waits{};
    std::uint64_t upload_bytes{};
    std::uint64_t readback_bytes{};
    std::uint64_t fence_us{};
    std::uint64_t zero_copy_bytes{};
    std::uint64_t staged_bytes{};

private:
    Core() = default;
    bool create_root_signature() noexcept;
    bool ensure_ring(std::uint64_t bytes) noexcept;
    bool ensure_readback(std::uint64_t bytes) noexcept;

    ComPtr<ID3D12Device> device_;
    ComPtr<ID3D12CommandQueue> queue_;
    ComPtr<ID3D12RootSignature> root_;
    ComPtr<ID3D12CommandAllocator> allocator_;
    ComPtr<ID3D12GraphicsCommandList> list_;
    ComPtr<ID3D12Fence> fence_;
    HANDLE event_{};
    std::uint64_t fence_value_{};
    bool recording_{};
    bool in_flight_{};

    Buffer ring_;      // staging for DEFAULT-heap writes
    Buffer readback_;  // READBACK heap for DEFAULT-heap results
    std::uint64_t ring_used_{};
    std::unordered_map<ID3D12Resource*, D3D12_RESOURCE_STATES> state_;
    // Resources written as a UAV in the current list. A later SRV read of one of
    // these needs a UAV barrier: GPU upload heap resources cannot be transitioned,
    // so the state system alone does not order write-before-read.
    std::unordered_set<ID3D12Resource*> written_;
};

// Creates (and caches) a compute PSO from a blob under the shared root signature.
ID3D12PipelineState* pipeline(const void* code, std::size_t size, const char* name) noexcept;

// Hands out the device selected by the capability layer (owned by it).
bool device_from_caps(ID3D12Device** out) noexcept;

constexpr std::uint64_t align_up(std::uint64_t n, std::uint64_t a) noexcept {
    return (n + a - 1) / a * a;
}

}  // namespace zen::dx
