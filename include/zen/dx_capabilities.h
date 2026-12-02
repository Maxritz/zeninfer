#pragma once
#include <cstdint>
#include <cstdio>

// Direct3D 12 capability probe.
//
// The backend never assumes a vendor, a wave width, or a memory topology. It asks
// this layer what the selected device actually reports, then picks kernels and a
// residency policy from that answer:
//
//   tier 0  D3D12 compute at FL 11_0+            (fp32 kernels only)
//   tier 1  shader model 6.2+                    (+ wave ops, typed UAV formats)
//   tier 2  shader model 6.4+ and int8 dot ops    (+ DP4A decode/prefill)
//   tier 3  GPU-visible heaps (ReBAR / UMA)       (+ zero-copy weights, no staging)
//
// Anything above the tier a device reports is simply not offered, so the same
// binary runs on an Intel Xe iGPU, an Arc dGPU, an NVIDIA/AMD card, or WARP.
namespace zen::dx {

enum class Tier : int {
    none = 0,      // no usable D3D12 device
    baseline = 1,  // FL 11_0+, fp32 kernels
    wave = 2,      // SM 6.2+: wave intrinsics, typed UAV loads
    math = 3,      // SM 6.4+: DP4A / native fp16 math
    zero_copy = 4, // GPU upload heap (ReBAR) or unified memory: no staging copies
};

const char* tier_name(Tier tier) noexcept;

struct Adapter {
    char name[128]{};
    char driver[64]{};
    std::uint32_t vendor_id{};
    std::uint32_t device_id{};
    std::uint64_t luid{};          // opaque: stable per adapter on this machine
    std::uint64_t dedicated_vram{};  // DXGI LOCAL segment, bytes
    std::uint64_t shared_memory{};   // DXGI NON_LOCAL segment, bytes
    std::uint64_t local_budget{};    // what this process may commit locally, bytes
    std::uint64_t local_usage{};     // this process currently holds locally, bytes
    int feature_level{};             // 110, 111, 120, 121, 122
    bool integrated{};               // shared-memory GPU (iGPU / APU)
    bool software{};                 // WARP / Basic Render Driver
};

struct Caps {
    bool available{};
    Tier tier{Tier::none};
    Adapter adapter{};

    // --- device features the kernels select on ------------------------------
    unsigned shader_model_major{};  // 6 on every supported D3D12 device
    unsigned shader_model_minor{};  // 0..8; 4+ enables dot4add_i8packed
    bool wave_ops{};                // SM 6.0 wave intrinsics + WaveGetLaneCount
    bool int8_dot{};                // dot4add_i8packed usable (SM 6.4 target)
    bool native_fp16{};             // 16-bit shader ops (math only, not storage)
    bool atomic64{};
    bool typed_uav_extra_formats{};
    bool resource_binding_tier3{};  // SM 6.6-class binding
    bool enhanced_barriers{};       // D3D12_OPTIONS12 EnhancedBarriersSupported
    bool meta_command{};            // OPTIONS11 MetaCommandSupported
    bool gpu_upload_heap{};         // D3D12_OPTIONS16.GPUUploadHeapSupported (ReBAR)
    bool uma{};                     // adapter's local memory is system memory

    // --- external capabilities ---------------------------------------------
    bool directstorage{};  // dstorage.dll + a device the runtime accepts
    // D3D12SDKVersion this executable exports (722 == Agility redist staged beside
    // the binaries, 0 == inbox). Reading it here is also what links the export into
    // every executable that opens a device through this probe: without a reference
    // the linker drops that object and the loader quietly falls back to System32.
    unsigned agility_sdk_version{};
    bool npu{};            // a ComputeAccelerator PnP device exists on the machine
    char npu_name[128]{};

    // --- practical limits ---------------------------------------------------
    std::uint64_t weight_budget{};  // bytes the backend may keep resident for weights
    std::uint64_t upload_window{};  // largest single upload heap allocation accepted

    char notes[512]{};  // why the tier is what it is, human readable
};

// Enumerates adapters and probes the best one. Result is cached; `force` re-probes.
// Logging is opt-in: ZEN_DX_VERBOSE=1 prints the per-adapter table.
const Caps& caps(bool force = false) noexcept;

// Opens the device the caps describe. Kept separate so a probe tool can report
// capabilities without paying for PSO compilation.
bool open_device() noexcept;
void close_device() noexcept;

// Human-readable report, one line per fact, to the given stream.
void print_report(std::FILE* out = stdout) noexcept;

// Residency policy derived from the caps:
//   true  -> every buffer (weights, activations) lives in a CPU-visible GPU heap,
//            so host writes are the upload: no staging, no copy packets.
//   false -> weights go to DEFAULT memory through a staging ring.
bool zero_copy_memory() noexcept;

}  // namespace zen::dx
