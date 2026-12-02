// Direct3D 12 capability probe: one place that knows how to ask a device what it
// can do. Everything the backend selects on (kernel variants, residency policy,
// whether weights can be written straight into GPU memory) is decided from this.
#include "zen/dx_capabilities.h"
#include "zen/d3d12_backend.h"

#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>

#include <d3d12.h>
#include <dxgi1_6.h>
#include <setupapi.h>
#include <wrl/client.h>
#if defined(ZEN_HAS_DSTORAGE)
#include <dstorage.h>
#endif

#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

namespace zen::dx {
namespace {

using Microsoft::WRL::ComPtr;

bool env_flag(const char* name) {
    const char* v = std::getenv(name);
    return v && v[0] && v[0] != '0';
}

unsigned long long env_u64(const char* name) {
    const char* v = std::getenv(name);
    if (!v || !v[0]) return 0;
    char* end = nullptr;
    const unsigned long long parsed = std::strtoull(v, &end, 0);
    return (end && end != v) ? parsed : 0;
}

struct AdapterChoice {
    ComPtr<IDXGIAdapter1> adapter;
    DXGI_ADAPTER_DESC1 desc{};
    bool software{};
};

// Enumerates every adapter once and returns them in the order the user asked for:
// explicit index, explicit name substring, else DXGI's high-performance preference.
bool enumerate_adapters(std::vector<AdapterChoice>& out) {
    ComPtr<IDXGIFactory6> factory6;
    ComPtr<IDXGIFactory1> factory1;
    if (FAILED(CreateDXGIFactory2(0, IID_PPV_ARGS(&factory6)))) {
        if (FAILED(CreateDXGIFactory1(IID_PPV_ARGS(&factory1)))) return false;
    } else {
        factory1 = factory6;
    }

    const auto push = [&](IDXGIAdapter1* raw) {
        if (!raw) return;
        AdapterChoice c;
        c.adapter = raw;
        raw->GetDesc1(&c.desc);
        c.software = (c.desc.Flags & DXGI_ADAPTER_FLAG_SOFTWARE) != 0;
        out.push_back(std::move(c));
    };

    // Vendor-neutral order: DXGI's own preference list first, then anything it
    // left out. EnumAdapterByGpuPreference is the only supported way to see the
    // order the OS would actually use.
    std::vector<LUID> seen;
    if (factory6) {
        for (UINT i = 0;; ++i) {
            ComPtr<IDXGIAdapter1> a;
            if (factory6->EnumAdapterByGpuPreference(
                    i, DXGI_GPU_PREFERENCE_HIGH_PERFORMANCE, IID_PPV_ARGS(&a)) != S_OK)
                break;
            DXGI_ADAPTER_DESC1 d{};
            a->GetDesc1(&d);
            seen.push_back(d.AdapterLuid);
            push(a.Get());
        }
    }
    for (UINT i = 0;; ++i) {
        ComPtr<IDXGIAdapter1> a;
        if (factory1->EnumAdapters1(i, &a) != S_OK) break;
        DXGI_ADAPTER_DESC1 d{};
        a->GetDesc1(&d);
        const bool dup = std::any_of(seen.begin(), seen.end(), [&](const LUID& l) {
            return l.LowPart == d.AdapterLuid.LowPart && l.HighPart == d.AdapterLuid.HighPart;
        });
        if (!dup) push(a.Get());
    }
    return !out.empty();
}

std::wstring widen(const char* s) {
    wchar_t buf[512];
    MultiByteToWideChar(CP_UTF8, 0, s, -1, buf, 512);
    return buf;
}

bool name_matches(const DXGI_ADAPTER_DESC1& desc, const wchar_t* needle) {
    return desc.Description && wcsstr(desc.Description, needle) != nullptr;
}

unsigned query_max_shader_model(ID3D12Device* device) {
    // Ask for the newest form first; a device that does not know it fails the
    // query, not the device. Return value is encoded as major * 10 + minor.
    for (int minor = 8; minor >= 0; --minor) {
        D3D12_FEATURE_DATA_SHADER_MODEL sm{};
        sm.HighestShaderModel = static_cast<D3D_SHADER_MODEL>(0x60 + minor);
        if (SUCCEEDED(device->CheckFeatureSupport(D3D12_FEATURE_SHADER_MODEL, &sm, sizeof(sm))) &&
            sm.HighestShaderModel >= sm.HighestShaderModel) {
            return static_cast<unsigned>(sm.HighestShaderModel) - 0x60;
        }
    }
    return 0;
}

void query_npu(Caps& c) {
    // NPUs are not D3D12 devices; they appear as ComputeAccelerator PnP devices.
    // Detected so the report tells the truth about the machine, and so a future
    // DirectML/ONNX execution provider can be selected without re-probing.
    static const GUID kComputeAccelerator = {
        0xF01A9D53, 0x3FF6, 0x48D2, {0x9F, 0x97, 0xC8, 0xA7, 0x00, 0x4B, 0xE1, 0x0C}};
    HDEVINFO info = SetupDiGetClassDevsW(&kComputeAccelerator, nullptr, nullptr,
                                         DIGCF_PRESENT);
    if (info == INVALID_HANDLE_VALUE) return;
    SP_DEVINFO_DATA data{};
    data.cbSize = sizeof(data);
    for (DWORD i = 0; SetupDiEnumDeviceInfo(info, i, &data); ++i) {
        char desc[256]{};
        if (SetupDiGetDeviceRegistryPropertyA(info, &data, SPDRP_DEVICEDESC, nullptr,
                                              reinterpret_cast<PBYTE>(desc), sizeof(desc) - 1,
                                              nullptr) &&
            desc[0]) {
            c.npu = true;
            std::snprintf(c.npu_name, sizeof(c.npu_name), "%s", desc);
            break;
        }
    }
    SetupDiDestroyDeviceInfoList(info);
}

// Path of a DLL if it is already loaded in this process, else "(not loaded)".
std::string loaded_module_path(const char* module) {
    const HMODULE handle = GetModuleHandleA(module);
    if (!handle) return "(not loaded)";
    char path[MAX_PATH]{};
    const DWORD n = GetModuleFileNameA(handle, path, MAX_PATH);
    return n ? std::string(path, n) : std::string("(unknown)");
}

bool probe_directstorage() {
#if defined(ZEN_HAS_DSTORAGE)
    // The import alone is not proof: dstorage.dll resolves dstoragecore.dll at
    // runtime, so ask the factory. A machine without the redistributable fails
    // here rather than at the first read.
    //
    // Asking the factory also selects which copy is in use: the loader resolves
    // dstorage.dll from the application directory before System32, and that DLL
    // resolves its own core from its own directory. The build stages both from
    // ZEN_DSTORAGE_DIR beside the binaries, so this is the staged redist or nothing.
    //
    // Loaded by name rather than through the import library, because a hard import
    // would make dstorage.dll a start-up dependency of every executable that probes
    // capabilities: a machine without the redistributable must still open the device
    // and simply report DirectStorage as unavailable.
    using GetFactoryFn = HRESULT (WINAPI*)(REFIID, void**);
    const HMODULE lib = LoadLibraryW(L"dstorage.dll");
    if (!lib) return false;
    const auto get_factory = reinterpret_cast<GetFactoryFn>(
        reinterpret_cast<void*>(GetProcAddress(lib, "DStorageGetFactory")));
    if (!get_factory) return false;
    // Deliberately not freed: the runtime is used again by dstorage_loader.cpp, and
    // a released-but-still-imported module cannot be loaded a second time.
    // Measured with this machine's staged 1.4.0-preview1 core (its DStorageSDKVersion
    // export is 400): the core loads, but every DStorageGetFactory call - including a
    // direct DStorageGetFactoryCore with this header's IDStorageFactory IID, from a
    // binary that exports DStorageSDKVersion itself - returns E_NOINTERFACE. The core
    // checks AllowDevelopmentWithoutDevLicense (Developer Mode) under HKLM's
    // AppModelUnlock/Appx before it looks at the IID at all, and that value is unset
    // here, so the call fails on a developer-mode machine regardless of the request.
    // DirectStorage is then reported unavailable because it is, not because the probe
    // is wrong; the hr below says which of the two happened.
    Microsoft::WRL::ComPtr<IDStorageFactory> factory;
    const HRESULT hr = get_factory(IID_PPV_ARGS(&factory));
    if (SUCCEEDED(hr) && factory) return true;
    if (std::getenv("ZEN_DEBUG_CAPS"))
        std::fprintf(stderr, "[caps] DStorageGetFactory hr=0x%08lx core=%s\n",
                     static_cast<unsigned long>(hr),
                     loaded_module_path("dstoragecore.dll").c_str());
    return false;
#else
    return false;
#endif
}

Caps g_caps;
bool g_probed = false;
bool g_device_open = false;
ComPtr<ID3D12Device> g_device;

}  // namespace

const char* tier_name(Tier tier) noexcept {
    switch (tier) {
        case Tier::none: return "none";
        case Tier::baseline: return "baseline (fp32 compute)";
        case Tier::wave: return "wave (SM 6.2, subgroups)";
        case Tier::math: return "math (SM 6.4, int8 dot / fp16)";
        case Tier::zero_copy: return "zero-copy (GPU upload heap / UMA)";
    }
    return "unknown";
}

bool zero_copy_memory() noexcept { return caps().gpu_upload_heap || caps().uma; }

const Caps& caps(bool force) noexcept {
    if (g_probed && !force) return g_caps;
    g_probed = true;
    g_caps = Caps{};

    std::vector<AdapterChoice> adapters;
    if (!enumerate_adapters(adapters)) {
        std::snprintf(g_caps.notes, sizeof(g_caps.notes), "no DXGI adapter enumerated");
        return g_caps;
    }

    // Selection order: explicit index (ZEN_DX_ADAPTER=0), explicit name substring,
    // then the first hardware adapter DXGI prefers. WARP is only used when asked
    // for or when nothing else exists, because it is ~100x slower for these kernels.
    int pick = -1;
    const char* want = std::getenv("ZEN_DX_ADAPTER");
    const bool want_warp = env_flag("ZEN_DX_WARP");
    if (want && want[0]) {
        char* end = nullptr;
        const long idx = std::strtol(want, &end, 10);
        if (end && end != want && idx >= 0 && static_cast<std::size_t>(idx) < adapters.size())
            pick = static_cast<int>(idx);
        if (pick < 0) {
            const std::wstring needle = widen(want);
            for (std::size_t i = 0; i < adapters.size(); ++i) {
                if (name_matches(adapters[i].desc, needle.c_str())) {
                    pick = static_cast<int>(i);
                    break;
                }
            }
        }
    }
    if (pick < 0) {
        for (std::size_t i = 0; i < adapters.size(); ++i) {
            if (adapters[i].software == want_warp) {
                pick = static_cast<int>(i);
                break;
            }
        }
    }
    if (pick < 0) {
        std::snprintf(g_caps.notes, sizeof(g_caps.notes), "no adapter matched the request");
        return g_caps;
    }

    const AdapterChoice& chosen = adapters[static_cast<std::size_t>(pick)];
    ComPtr<ID3D12Device> device;
    const HRESULT create_hr = D3D12CreateDevice(chosen.adapter.Get(), D3D_FEATURE_LEVEL_11_0,
                                                IID_PPV_ARGS(&device));
    if (FAILED(create_hr)) {
        // The code matters: 0x887E0003 is D3D12_ERROR_INVALID_REDIST, which means the
        // Agility redist this executable pinned (D3D12SDKVersion) is not the one the
        // loader ended up with, not that the adapter cannot run D3D12 at all.
        std::snprintf(g_caps.notes, sizeof(g_caps.notes),
                      "D3D12CreateDevice failed on '%ls' hr=0x%08lx (%s)", chosen.desc.Description,
                      static_cast<unsigned long>(create_hr),
                      loaded_module_path("D3D12Core.dll").c_str());
        if (std::getenv("ZEN_DEBUG_CAPS"))
            std::fprintf(stderr, "[caps] agility=%u D3D12Core=%s\n",
                         zen::d3d12::agility_version(),
                         loaded_module_path("D3D12Core.dll").c_str());
        return g_caps;
    }

    char name_utf8[128]{};
    WideCharToMultiByte(CP_UTF8, 0, chosen.desc.Description, -1, name_utf8, sizeof(name_utf8) - 1,
                        nullptr, nullptr);

    Adapter& a = g_caps.adapter;
    std::snprintf(a.name, sizeof(a.name), "%s", name_utf8);
    a.vendor_id = chosen.desc.VendorId;
    a.device_id = chosen.desc.DeviceId;
    a.dedicated_vram = chosen.desc.DedicatedVideoMemory;
    a.shared_memory = chosen.desc.SharedSystemMemory;
    a.luid = (static_cast<std::uint64_t>(chosen.desc.AdapterLuid.HighPart) << 32) |
             chosen.desc.AdapterLuid.LowPart;
    a.software = chosen.software;
    // DXGI does not expose the driver version of an adapter; the WDDM version is
    // available from the registry, which is out of scope for a capability probe.
    std::snprintf(a.driver, sizeof(a.driver), "WDDM");

    D3D12_FEATURE_DATA_ARCHITECTURE arch{};
    if (SUCCEEDED(device->CheckFeatureSupport(D3D12_FEATURE_ARCHITECTURE, &arch, sizeof(arch)))) {
        g_caps.uma = arch.UMA != FALSE;
    }
    a.integrated = g_caps.uma || (a.dedicated_vram < (1ull << 30) && a.shared_memory > (1ull << 30));

    g_caps.shader_model_minor = query_max_shader_model(device.Get());
    g_caps.shader_model_major = 6;
    a.feature_level = 122;
    {
        D3D12_FEATURE_DATA_FEATURE_LEVELS levels{};
        const D3D_FEATURE_LEVEL wanted[] = {
            D3D_FEATURE_LEVEL_12_2, D3D_FEATURE_LEVEL_12_1, D3D_FEATURE_LEVEL_12_0,
            D3D_FEATURE_LEVEL_11_1, D3D_FEATURE_LEVEL_11_0};
        levels.NumFeatureLevels = _countof(wanted);
        levels.pFeatureLevelsRequested = wanted;
        levels.MaxSupportedFeatureLevel = D3D_FEATURE_LEVEL_11_0;
        if (SUCCEEDED(device->CheckFeatureSupport(D3D12_FEATURE_FEATURE_LEVELS, &levels,
                                                  sizeof(levels)))) {
            switch (levels.MaxSupportedFeatureLevel) {
                case D3D_FEATURE_LEVEL_12_2: a.feature_level = 122; break;
                case D3D_FEATURE_LEVEL_12_1: a.feature_level = 121; break;
                case D3D_FEATURE_LEVEL_12_0: a.feature_level = 120; break;
                case D3D_FEATURE_LEVEL_11_1: a.feature_level = 111; break;
                default: a.feature_level = 110; break;
            }
        }
    }

    D3D12_FEATURE_DATA_D3D12_OPTIONS opts{};
    if (SUCCEEDED(device->CheckFeatureSupport(D3D12_FEATURE_D3D12_OPTIONS, &opts, sizeof(opts)))) {
        g_caps.resource_binding_tier3 =
            opts.ResourceBindingTier >= D3D12_RESOURCE_BINDING_TIER_3;
    }
    D3D12_FEATURE_DATA_D3D12_OPTIONS1 opts1{};
    if (SUCCEEDED(device->CheckFeatureSupport(D3D12_FEATURE_D3D12_OPTIONS1, &opts1, sizeof(opts1)))) {
        g_caps.wave_ops = opts1.WaveOps != FALSE;
        g_caps.atomic64 = opts1.Int64ShaderOps != FALSE;
    }
    D3D12_FEATURE_DATA_D3D12_OPTIONS3 opts3{};
    if (SUCCEEDED(device->CheckFeatureSupport(D3D12_FEATURE_D3D12_OPTIONS3, &opts3, sizeof(opts3)))) {
        // no field the kernels need; the query is here so old runtimes fail it early
    }
    D3D12_FEATURE_DATA_D3D12_OPTIONS4 opts4{};
    if (SUCCEEDED(device->CheckFeatureSupport(D3D12_FEATURE_D3D12_OPTIONS4, &opts4, sizeof(opts4)))) {
        g_caps.native_fp16 = opts4.Native16BitShaderOpsSupported != FALSE;
    }
    D3D12_FEATURE_DATA_D3D12_OPTIONS9 opts9{};
    if (SUCCEEDED(device->CheckFeatureSupport(D3D12_FEATURE_D3D12_OPTIONS9, &opts9, sizeof(opts9)))) {
        g_caps.atomic64 = g_caps.atomic64 || opts9.AtomicInt64OnTypedResourceSupported;
    }
    D3D12_FEATURE_DATA_D3D12_OPTIONS12 opts12{};
    if (SUCCEEDED(device->CheckFeatureSupport(D3D12_FEATURE_D3D12_OPTIONS12, &opts12,
                                              sizeof(opts12)))) {
        g_caps.enhanced_barriers = opts12.EnhancedBarriersSupported != FALSE;
        g_caps.meta_command = false;
    }
    D3D12_FEATURE_DATA_D3D12_OPTIONS16 opts16{};
    if (SUCCEEDED(device->CheckFeatureSupport(D3D12_FEATURE_D3D12_OPTIONS16, &opts16,
                                              sizeof(opts16)))) {
        g_caps.gpu_upload_heap = opts16.GPUUploadHeapSupported != FALSE;
    }
    g_caps.typed_uav_extra_formats = g_caps.resource_binding_tier3;

    // int8 dot instructions are gated by the shader model target, not by a query:
    // dot4add_i8packed exists from SM 6.4 in the DXIL spec. A device that cannot
    // execute it fails PSO creation, so the backend compiles a fp32 fallback too.
    g_caps.int8_dot = g_caps.shader_model_major >= 6 && g_caps.shader_model_minor >= 4;
    g_caps.available = true;

#if defined(ZEN_HAS_DSTORAGE)
    g_caps.directstorage = probe_directstorage();
    // Also the reference that keeps agility_export's D3D12SDKVersion in this image.
    g_caps.agility_sdk_version = zen::d3d12::agility_version();
#endif
    query_npu(g_caps);

    // --- the tier the rest of the backend reads -------------------------------
    g_caps.tier = Tier::baseline;
    if (g_caps.wave_ops && g_caps.shader_model_minor >= 2) g_caps.tier = Tier::wave;
    if (g_caps.int8_dot) g_caps.tier = Tier::math;
    if (g_caps.gpu_upload_heap || g_caps.uma) g_caps.tier = Tier::zero_copy;

    // --- residency budget -----------------------------------------------------
    {
        ComPtr<IDXGIAdapter3> adapter3;
        if (SUCCEEDED(chosen.adapter.As(&adapter3))) {
            DXGI_QUERY_VIDEO_MEMORY_INFO info{};
            if (SUCCEEDED(adapter3->QueryVideoMemoryInfo(0, DXGI_MEMORY_SEGMENT_GROUP_LOCAL,
                                                         &info))) {
                a.local_budget = info.Budget;
                a.local_usage = info.CurrentUsage;
            }
        }
    }
    const std::uint64_t heap = g_caps.uma
        ? (a.shared_memory ? a.shared_memory : a.dedicated_vram)
        : a.dedicated_vram;
    std::uint64_t budget = a.local_budget ? a.local_budget : heap;
    if (budget) budget = budget / 4 * 3;  // keep a quarter for the compositor and scratch
    const std::uint64_t requested = env_u64("ZEN_DX_WEIGHT_MB");
    if (requested) budget = std::min(budget, requested * 1024ull * 1024ull);
    g_caps.weight_budget = budget;

    // GPU upload heaps are carved from the same local budget; a single allocation
    // larger than this is refused up front instead of failing mid-upload.
    g_caps.upload_window = budget ? budget / 2 : (4ull << 30);

    std::snprintf(g_caps.notes, sizeof(g_caps.notes),
                  "FL %d max, SM 6.%u, wave=%d int8dot=%d fp16=%d rebar=%d uma=%d ds=%d npu=%d",
                  a.feature_level / 10, g_caps.shader_model_minor, int(g_caps.wave_ops),
                  int(g_caps.int8_dot), int(g_caps.native_fp16), int(g_caps.gpu_upload_heap),
                  int(g_caps.uma), int(g_caps.directstorage), int(g_caps.npu));

    if (env_flag("ZEN_DX_VERBOSE")) {
        std::printf("[dx] adapter table (chosen #%d):\n", pick);
        for (std::size_t i = 0; i < adapters.size(); ++i) {
            std::printf("[dx]   #%zu %ls vram=%llu MB shared=%llu MB%s\n", i,
                        adapters[i].desc.Description,
                        static_cast<unsigned long long>(adapters[i].desc.DedicatedVideoMemory >> 20),
                        static_cast<unsigned long long>(adapters[i].desc.SharedSystemMemory >> 20),
                        static_cast<int>(i) == pick ? "  <- chosen" : "");
        }
    }
    return g_caps;
}

bool open_device() noexcept {
    if (g_device_open) return true;
    if (std::getenv("ZEN_DX_DEBUG")) {
        ComPtr<ID3D12Debug> debug;
        if (SUCCEEDED(D3D12GetDebugInterface(IID_PPV_ARGS(&debug)))) {
            debug->EnableDebugLayer();
            std::printf("[dx] debug layer enabled\n");
        }
    }
    const Caps& c = caps();
    if (!c.available) return false;

    std::vector<AdapterChoice> adapters;
    if (!enumerate_adapters(adapters)) return false;
    for (const AdapterChoice& a : adapters) {
        const std::uint64_t luid =
            (static_cast<std::uint64_t>(a.desc.AdapterLuid.HighPart) << 32) |
            a.desc.AdapterLuid.LowPart;
        if (luid != c.adapter.luid) continue;
        if (SUCCEEDED(D3D12CreateDevice(a.adapter.Get(), D3D_FEATURE_LEVEL_11_0,
                                        IID_PPV_ARGS(&g_device)))) {
            g_device_open = true;
            return true;
        }
    }
    return false;
}

void close_device() noexcept {
    g_device.Reset();
    g_device_open = false;
}

bool device_from_caps(ID3D12Device** out) noexcept {
    if (!out || !open_device()) return false;
    g_device->AddRef();
    *out = g_device.Get();
    return true;
}

void print_report(std::FILE* out) noexcept {
    const Caps& c = caps();
    if (!c.available) {
        std::fprintf(out, "[dx] no Direct3D 12 device: %s\n", c.notes);
        return;
    }
    const Adapter& a = c.adapter;
    std::fprintf(out, "Direct3D 12 capabilities\n");
    std::fprintf(out, "  adapter          : %s\n", a.name);
    std::fprintf(out, "  vendor/device    : 0x%04X:0x%04X%s%s\n", a.vendor_id, a.device_id,
                 a.integrated ? " (integrated)" : "", a.software ? " (software)" : "");
    std::fprintf(out, "  driver           : %s\n", a.driver);
    std::fprintf(out, "  feature level    : %d.%d\n", a.feature_level / 100,
                 (a.feature_level / 10) % 10);
    std::fprintf(out, "  shader model     : 6.%u\n", c.shader_model_minor);
    std::fprintf(out, "  memory           : vram=%llu MB shared=%llu MB budget=%llu MB\n",
                 static_cast<unsigned long long>(a.dedicated_vram >> 20),
                 static_cast<unsigned long long>(a.shared_memory >> 20),
                 static_cast<unsigned long long>(c.weight_budget >> 20));
    std::fprintf(out, "  tier             : %s\n", tier_name(c.tier));
    std::fprintf(out, "  wave ops         : %s\n", c.wave_ops ? "yes" : "no");
    std::fprintf(out, "  int8 dot (DP4A)  : %s\n", c.int8_dot ? "yes" : "no");
    std::fprintf(out, "  native fp16      : %s\n", c.native_fp16 ? "yes" : "no");
    std::fprintf(out, "  atomic int64     : %s\n", c.atomic64 ? "yes" : "no");
    std::fprintf(out, "  enhanced barriers: %s\n", c.enhanced_barriers ? "yes" : "no");
    std::fprintf(out, "  GPU upload heap  : %s%s\n", c.gpu_upload_heap ? "yes" : "no",
                 c.gpu_upload_heap ? " (ReBAR-class: zero-copy weights)" : "");
    std::fprintf(out, "  unified memory   : %s\n", c.uma ? "yes" : "no");
    std::fprintf(out, "  DirectStorage    : %s\n", c.directstorage ? "yes" : "no");
    // Where each external runtime was actually loaded from. The staged copies beside
    // the exe win over any system installation, and a run that silently picked up a
    // different build is the first thing to rule out when a device or read fails.
    std::fprintf(out, "  runtimes         : D3D12Core=%s dstorage=%s dstoragecore=%s agility=%u\n",
                 loaded_module_path("D3D12Core.dll").c_str(),
                 loaded_module_path("dstorage.dll").c_str(),
                 loaded_module_path("dstoragecore.dll").c_str(), c.agility_sdk_version);
    std::fprintf(out, "  NPU              : %s\n", c.npu ? c.npu_name : "none");
    std::fprintf(out, "  decision         : %s\n", c.notes);
    std::fflush(out);
}

}  // namespace zen::dx
