#include "dx_core.h"

#include <algorithm>
#include <cstdio>
#include <cstdlib>

#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>

namespace zen::dx {
namespace {

bool verbose() {
    static const bool v = [] {
        const char* e = std::getenv("ZEN_DX_VERBOSE");
        return e && e[0] && e[0] != '0';
    }();
    return v;
}

std::uint64_t now_us() {
    static const double ticks_per_us = [] {
        LARGE_INTEGER f{};
        QueryPerformanceFrequency(&f);
        return static_cast<double>(f.QuadPart) / 1e6;
    }();
    LARGE_INTEGER c{};
    QueryPerformanceCounter(&c);
    return static_cast<std::uint64_t>(static_cast<double>(c.QuadPart) / ticks_per_us);
}

}  // namespace

Core& Core::get() noexcept {
    static Core core;
    return core;
}

bool Core::init() noexcept {
    if (ready()) return true;
    // The capability layer owns adapter selection; it hands over the device it
    // probed so the two layers can never disagree about which GPU is in use.
    if (!device_from_caps(device_.ReleaseAndGetAddressOf()) || !device_) {
        std::printf("[dx] no device\n");
        return false;
    }

    ID3D12Device* dev = device_.Get();
    D3D12_COMMAND_QUEUE_DESC qd{};
    qd.Type = D3D12_COMMAND_LIST_TYPE_COMPUTE;
    qd.Flags = D3D12_COMMAND_QUEUE_FLAG_NONE;
    qd.Priority = D3D12_COMMAND_QUEUE_PRIORITY_NORMAL;
    if (FAILED(dev->CreateCommandQueue(&qd, IID_PPV_ARGS(&queue_)))) {
        std::printf("[dx] CreateCommandQueue failed\n");
        return false;
    }
    if (FAILED(dev->CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_COMPUTE,
                                           IID_PPV_ARGS(&allocator_)))) {
        return false;
    }
    if (FAILED(dev->CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_COMPUTE, allocator_.Get(),
                                      nullptr, IID_PPV_ARGS(&list_)))) {
        return false;
    }
    list_->Close();
    if (FAILED(dev->CreateFence(0, D3D12_FENCE_FLAG_NONE, IID_PPV_ARGS(&fence_)))) return false;
    event_ = CreateEventW(nullptr, FALSE, FALSE, nullptr);
    if (!event_) return false;
    if (!create_root_signature()) return false;

    if (verbose()) std::printf("[dx] core ready on %s\n", caps().adapter.name);
    return true;
}

void Core::shutdown() noexcept {
    if (queue_ && fence_) {
        ++fence_value_;
        queue_->Signal(fence_.Get(), fence_value_);
        if (event_) WaitForSingleObject(event_, 2000);
    }
    state_.clear();
    ring_.reset();
    readback_.reset();
    list_.Reset();
    allocator_.Reset();
    fence_.Reset();
    queue_.Reset();
    root_.Reset();
    device_.Reset();
    close_device();
    if (event_) {
        CloseHandle(event_);
        event_ = nullptr;
    }
    fence_value_ = 0;
    recording_ = false;
    in_flight_ = false;
}

bool Core::ready() const noexcept { return device_ && queue_ && list_; }

bool Core::create_root_signature() noexcept {
    D3D12_ROOT_PARAMETER params[1 + kMaxSrv + kMaxUav]{};

    params[0].ParameterType = D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS;
    params[0].Constants.ShaderRegister = 0;
    params[0].Constants.RegisterSpace = 0;
    params[0].Constants.Num32BitValues = 16;
    params[0].ShaderVisibility = D3D12_SHADER_VISIBILITY_ALL;

    for (unsigned i = 0; i < kMaxSrv; ++i) {
        params[1 + i].ParameterType = D3D12_ROOT_PARAMETER_TYPE_SRV;
        params[1 + i].Descriptor.ShaderRegister = i;
        params[1 + i].Descriptor.RegisterSpace = 0;
        params[1 + i].ShaderVisibility = D3D12_SHADER_VISIBILITY_ALL;
    }
    for (unsigned i = 0; i < kMaxUav; ++i) {
        params[1 + kMaxSrv + i].ParameterType = D3D12_ROOT_PARAMETER_TYPE_UAV;
        params[1 + kMaxSrv + i].Descriptor.ShaderRegister = i;
        params[1 + kMaxSrv + i].Descriptor.RegisterSpace = 0;
        params[1 + kMaxSrv + i].ShaderVisibility = D3D12_SHADER_VISIBILITY_ALL;
    }

    D3D12_ROOT_SIGNATURE_DESC desc{};
    desc.NumParameters = _countof(params);
    desc.pParameters = params;
    desc.NumStaticSamplers = 0;
    desc.pStaticSamplers = nullptr;
    desc.Flags = D3D12_ROOT_SIGNATURE_FLAG_DENY_VERTEX_SHADER_ROOT_ACCESS |
                 D3D12_ROOT_SIGNATURE_FLAG_DENY_HULL_SHADER_ROOT_ACCESS |
                 D3D12_ROOT_SIGNATURE_FLAG_DENY_DOMAIN_SHADER_ROOT_ACCESS |
                 D3D12_ROOT_SIGNATURE_FLAG_DENY_GEOMETRY_SHADER_ROOT_ACCESS |
                 D3D12_ROOT_SIGNATURE_FLAG_DENY_PIXEL_SHADER_ROOT_ACCESS;

    ComPtr<ID3DBlob> blob;
    ComPtr<ID3DBlob> error;
    const HRESULT hr = D3D12SerializeRootSignature(&desc, D3D_ROOT_SIGNATURE_VERSION_1_0,
                                                   &blob, &error);
    if (FAILED(hr)) {
        if (error) std::printf("[dx] root signature: %s\n",
                               static_cast<const char*>(error->GetBufferPointer()));
        return false;
    }
    if (FAILED(device_->CreateRootSignature(0, blob->GetBufferPointer(), blob->GetBufferSize(),
                                            IID_PPV_ARGS(&root_)))) {
        return false;
    }
    return true;
}

bool Core::create(std::uint64_t bytes, bool want_cpu, Buffer& out, const char* tag) noexcept {
    if (!device_ || bytes == 0) return false;
    const Caps& c = caps();
    bytes = align_up(bytes, 256);
    if (c.upload_window && bytes > c.upload_window) {
        if (verbose())
            std::printf("[dx] %s: %llu MB exceeds the device upload window\n", tag ? tag : "buffer",
                        static_cast<unsigned long long>(bytes >> 20));
        return false;
    }

    const auto try_create = [&](D3D12_HEAP_TYPE type, D3D12_RESOURCE_STATES state,
                                bool cpu_visible, bool zero_copy) {
        D3D12_HEAP_PROPERTIES heap{};
        heap.Type = type;
        heap.CPUPageProperty = D3D12_CPU_PAGE_PROPERTY_UNKNOWN;
        heap.MemoryPoolPreference = D3D12_MEMORY_POOL_UNKNOWN;
        heap.CreationNodeMask = 1;
        heap.VisibleNodeMask = 1;

        D3D12_RESOURCE_DESC desc{};
        desc.Dimension = D3D12_RESOURCE_DIMENSION_BUFFER;
        desc.Alignment = 0;
        desc.Width = bytes;
        desc.Height = 1;
        desc.DepthOrArraySize = 1;
        desc.MipLevels = 1;
        desc.Format = DXGI_FORMAT_UNKNOWN;
        desc.SampleDesc.Count = 1;
        desc.Layout = D3D12_TEXTURE_LAYOUT_ROW_MAJOR;
        desc.Flags = D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS;

        ComPtr<ID3D12Resource> res;
        const HRESULT hr = device_->CreateCommittedResource(&heap, D3D12_HEAP_FLAG_NONE,
                                                            &desc, state, nullptr,
                                                            IID_PPV_ARGS(&res));
        if (FAILED(hr)) {
            static bool reported = false;
            if (!reported) {
                reported = true;
                const HRESULT reason = device_->GetDeviceRemovedReason();
                std::printf("[dx] create %s: %llu bytes heap=%d hr=0x%08lX reason=0x%08lX\n",
                            tag ? tag : "buffer", static_cast<unsigned long long>(bytes),
                            static_cast<int>(type), static_cast<unsigned long>(hr),
                            static_cast<unsigned long>(reason));
                std::fflush(stdout);
            }
            return false;
        }
        out.resource = std::move(res);
        out.bytes = bytes;
        out.gva = out.resource->GetGPUVirtualAddress();
        out.cpu_visible = cpu_visible;
        out.zero_copy = zero_copy;
        out.cpu = nullptr;
        if (cpu_visible && FAILED(out.resource->Map(0, nullptr, &out.cpu))) {
            out.cpu = nullptr;
            out.cpu_visible = false;
        }
        state_[out.resource.Get()] = state;
        if (verbose())
            std::printf("[dx] create %s bytes=%llu gva=%llx zero_copy=%d cpu=%d\n",
                        tag ? tag : "buffer", static_cast<unsigned long long>(bytes),
                        static_cast<unsigned long long>(out.gva), int(zero_copy),
                        int(cpu_visible));
        return true;
    };

    // 1. ReBAR-class heap: CPU writes land in GPU-local memory. No staging at all.
    if (c.gpu_upload_heap) {
        if (try_create(D3D12_HEAP_TYPE_GPU_UPLOAD, D3D12_RESOURCE_STATE_GENERIC_READ, true, true))
            return true;
        if (verbose()) std::printf("[dx] %s: GPU upload heap rejected, falling back\n",
                                   tag ? tag : "buffer");
    }
    // 2. Unified-memory adapters: an UPLOAD heap is the same DRAM the GPU reads,
    //    but resources there cannot take UAV writes on every driver, so only
    //    read-mostly data (staging) takes this path via want_cpu.
    if (want_cpu && c.uma) {
        if (try_create(D3D12_HEAP_TYPE_UPLOAD, D3D12_RESOURCE_STATE_GENERIC_READ, true, false))
            return true;
    }
    // 3. Everything else: device-local, transitions tracked by this class.
    return try_create(D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_STATE_COMMON,
                      false, false);
}

bool Core::ensure_ring(std::uint64_t bytes) noexcept {
    if (ring_.valid() && ring_.bytes >= bytes) return true;
    ring_.reset();
    const std::uint64_t want = std::max<std::uint64_t>(bytes + (8ull << 20), 16ull << 20);
    D3D12_HEAP_PROPERTIES heap{};
    heap.Type = D3D12_HEAP_TYPE_UPLOAD;
    heap.CreationNodeMask = 1;
    heap.VisibleNodeMask = 1;
    D3D12_RESOURCE_DESC desc{};
    desc.Dimension = D3D12_RESOURCE_DIMENSION_BUFFER;
    desc.Width = want;
    desc.Height = 1;
    desc.DepthOrArraySize = 1;
    desc.MipLevels = 1;
    desc.Format = DXGI_FORMAT_UNKNOWN;
    desc.SampleDesc.Count = 1;
    desc.Layout = D3D12_TEXTURE_LAYOUT_ROW_MAJOR;
    ComPtr<ID3D12Resource> res;
    if (FAILED(device_->CreateCommittedResource(&heap, D3D12_HEAP_FLAG_NONE, &desc,
                                                D3D12_RESOURCE_STATE_GENERIC_READ, nullptr,
                                                IID_PPV_ARGS(&res))))
        return false;
    ring_.resource = std::move(res);
    ring_.bytes = want;
    ring_.gva = ring_.resource->GetGPUVirtualAddress();
    if (FAILED(ring_.resource->Map(0, nullptr, &ring_.cpu))) return false;
    ring_.cpu_visible = true;
    ring_used_ = 0;
    return true;
}

bool Core::ensure_readback(std::uint64_t bytes) noexcept {
    if (readback_.valid() && readback_.bytes >= bytes) return true;
    readback_.reset();
    const std::uint64_t want = std::max<std::uint64_t>(bytes, 4ull << 20);
    D3D12_HEAP_PROPERTIES heap{};
    heap.Type = D3D12_HEAP_TYPE_READBACK;
    heap.CreationNodeMask = 1;
    heap.VisibleNodeMask = 1;
    D3D12_RESOURCE_DESC desc{};
    desc.Dimension = D3D12_RESOURCE_DIMENSION_BUFFER;
    desc.Width = want;
    desc.Height = 1;
    desc.DepthOrArraySize = 1;
    desc.MipLevels = 1;
    desc.Format = DXGI_FORMAT_UNKNOWN;
    desc.SampleDesc.Count = 1;
    desc.Layout = D3D12_TEXTURE_LAYOUT_ROW_MAJOR;
    ComPtr<ID3D12Resource> res;
    if (FAILED(device_->CreateCommittedResource(&heap, D3D12_HEAP_FLAG_NONE, &desc,
                                                D3D12_RESOURCE_STATE_COPY_DEST, nullptr,
                                                IID_PPV_ARGS(&res))))
        return false;
    readback_.resource = std::move(res);
    readback_.bytes = want;
    readback_.gva = readback_.resource->GetGPUVirtualAddress();
    if (FAILED(readback_.resource->Map(0, nullptr, &readback_.cpu))) return false;
    readback_.cpu_visible = true;
    return true;
}

void Core::begin() noexcept {
    if (recording_) return;
    if (in_flight_) {
        wait();
    }
    allocator_->Reset();
    list_->Reset(allocator_.Get(), nullptr);
    recording_ = true;
    ring_used_ = 0;
    written_.clear();
}

void Core::use(Buffer& buffer, bool uav) noexcept {
    if (!buffer.resource) return;
    // GPU upload heap resources are pinned in GENERIC_READ by the runtime; a
    // transition on them fails validation, and buffer UAV access is implicitly
    // promoted, so only a UAV barrier is needed (added by dispatch).
    if (buffer.zero_copy) {
        // Pinned in GENERIC_READ: no transition is legal, but a read after a
        // write in this same list still needs the UAV barrier.
        if (!uav && written_.count(buffer.resource.Get()) != 0) {
            uav_barrier(buffer.resource.Get());
            written_.erase(buffer.resource.Get());
        }
        // A write here has no transition to order it, so the barrier emitted by
        // the next SRV use is the only thing keeping a later read from seeing
        // pre-dispatch (often much older) contents. Record every write, not just
        // the ones that pass through Core::dispatch.
        if (uav) written_.insert(buffer.resource.Get());
        return;
    }
    if (!uav && written_.count(buffer.resource.Get()) != 0) {
        uav_barrier(buffer.resource.Get());
        written_.erase(buffer.resource.Get());
    }
    D3D12_RESOURCE_STATES& current = state_[buffer.resource.Get()];
    const D3D12_RESOURCE_STATES want =
        uav ? D3D12_RESOURCE_STATE_UNORDERED_ACCESS : D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE;
    if (current == want) return;
    D3D12_RESOURCE_BARRIER b{};
    b.Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
    b.Transition.pResource = buffer.resource.Get();
    b.Transition.StateBefore = current;
    b.Transition.StateAfter = want;
    b.Transition.Subresource = D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES;
    list_->ResourceBarrier(1, &b);
    current = want;
}

void Core::uav_barrier(ID3D12Resource* resource) noexcept {
    D3D12_RESOURCE_BARRIER b{};
    b.Type = D3D12_RESOURCE_BARRIER_TYPE_UAV;
    b.UAV.pResource = resource;
    list_->ResourceBarrier(1, &b);
}

void Core::transition(ID3D12Resource* resource, D3D12_RESOURCE_STATES before,
                      D3D12_RESOURCE_STATES after) noexcept {
    if (!resource || before == after) return;
    D3D12_RESOURCE_BARRIER b{};
    b.Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
    b.Transition.pResource = resource;
    b.Transition.StateBefore = before;
    b.Transition.StateAfter = after;
    b.Transition.Subresource = D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES;
    list_->ResourceBarrier(1, &b);
    state_[resource] = after;
}

void Core::copy(ID3D12Resource* dst, std::uint64_t dst_off, ID3D12Resource* src,
                std::uint64_t src_off, std::uint64_t bytes) noexcept {
    if (!dst || !src || bytes == 0) return;
    list_->CopyBufferRegion(dst, dst_off, src, src_off, bytes);
}

bool Core::write(Buffer& dst, std::uint64_t offset, const void* src,
                 std::uint64_t bytes) noexcept {
    if (!dst.valid() || bytes == 0) return true;
    if (offset + bytes > dst.bytes) return false;
    if (dst.cpu) {
        // A CPU write must not land while this buffer is still being consumed by
        // an open recording; the wait also settles any previous submission.
        if (recording_ || in_flight_) {
            if (!flush()) return false;
        }
        std::memcpy(static_cast<std::uint8_t*>(dst.cpu) + offset, src, bytes);
        upload_bytes += bytes;
        zero_copy_bytes += bytes;
        return true;
    }
    begin();
    if (!ensure_ring(bytes)) return false;
    if (ring_used_ + bytes > ring_.bytes) {
        if (!flush()) return false;
        begin();
        if (!ensure_ring(bytes)) return false;
    }
    std::memcpy(static_cast<std::uint8_t*>(ring_.cpu) + ring_used_, src, bytes);
    D3D12_RESOURCE_STATES& st = state_[dst.resource.Get()];
    if (st != D3D12_RESOURCE_STATE_COPY_DEST) {
        transition(dst.resource.Get(), st, D3D12_RESOURCE_STATE_COPY_DEST);
    }
    list_->CopyBufferRegion(dst.resource.Get(), offset, ring_.resource.Get(), ring_used_, bytes);
    ring_used_ = align_up(ring_used_ + bytes, 256);
    upload_bytes += bytes;
    staged_bytes += bytes;
    return true;
}

bool Core::read(Buffer& src, std::uint64_t offset, void* dst, std::uint64_t bytes) noexcept {
    if (!src.valid() || bytes == 0) return true;
    if (offset + bytes > src.bytes) return false;
    if (recording_ || in_flight_) {
        if (!flush()) return false;
    }
    if (src.cpu) {
        std::memcpy(dst, static_cast<const std::uint8_t*>(src.cpu) + offset, bytes);
        readback_bytes += bytes;
        return true;
    }
    begin();
    if (!ensure_readback(bytes)) return false;
    D3D12_RESOURCE_STATES& st = state_[src.resource.Get()];
    if (st != D3D12_RESOURCE_STATE_COPY_SOURCE) {
        transition(src.resource.Get(), st, D3D12_RESOURCE_STATE_COPY_SOURCE);
    }
    list_->CopyBufferRegion(readback_.resource.Get(), 0, src.resource.Get(), offset, bytes);
    if (!flush()) return false;
    std::memcpy(dst, readback_.cpu, bytes);
    readback_bytes += bytes;
    return true;
}

bool Core::dispatch(ID3D12PipelineState* pso, const Params& p, unsigned gx, unsigned gy,
                    unsigned gz, std::initializer_list<Buffer*> srvs,
                    std::initializer_list<Buffer*> uavs) noexcept {
    D3D12_GPU_VIRTUAL_ADDRESS sva[kMaxSrv]{};
    D3D12_GPU_VIRTUAL_ADDRESS uva[kMaxUav]{};
    unsigned ns = 0, nu = 0;
    for (Buffer* b : srvs) {
        if (!b || !b->valid() || ns >= kMaxSrv) return false;
        use(*b, false);
        sva[ns++] = b->gva;
    }
    for (Buffer* b : uavs) {
        if (!b || !b->valid() || nu >= kMaxUav) return false;
        use(*b, true);
        if (b->resource) written_.insert(b->resource.Get());
        // A UAV written by an earlier dispatch in this list may still be in
        // flight when the next one reads it; a UAV barrier is the only ordering
        // primitive that covers that within a list.
        const auto it = state_.find(b->resource.Get());
        if (it != state_.end() && it->second == D3D12_RESOURCE_STATE_UNORDERED_ACCESS)
            uav_barrier(b->resource.Get());
        uva[nu++] = b->gva;
    }
    return dispatch_raw(pso, p, sva, ns, uva, nu, gx, gy, gz);
}

bool Core::dispatch_raw(ID3D12PipelineState* pso, const Params& p,
                        const D3D12_GPU_VIRTUAL_ADDRESS* srvs, unsigned n_srvs,
                        const D3D12_GPU_VIRTUAL_ADDRESS* uavs, unsigned n_uavs, unsigned gx,
                        unsigned gy, unsigned gz) noexcept {
    if (!pso || !recording_) return false;
    list_->SetPipelineState(pso);
    list_->SetComputeRootSignature(root_.Get());
    list_->SetComputeRoot32BitConstants(0, 16, p.u.data(), 0);
    for (unsigned i = 0; i < n_srvs; ++i) {
        list_->SetComputeRootShaderResourceView(1 + i, srvs[i]);
    }
    for (unsigned i = 0; i < n_uavs; ++i) {
        list_->SetComputeRootUnorderedAccessView(1 + kMaxSrv + i, uavs[i]);
    }
    list_->Dispatch(gx, gy, gz);
    ++dispatches;
    return true;
}

bool Core::create_pso(const D3D12_COMPUTE_PIPELINE_STATE_DESC& desc,
                      ID3D12PipelineState** out) noexcept {
    if (!device_ || !root_ || !out) return false;
    D3D12_COMPUTE_PIPELINE_STATE_DESC local = desc;
    local.pRootSignature = root_.Get();
    return SUCCEEDED(device_->CreateComputePipelineState(&local, IID_PPV_ARGS(out)));
}

bool Core::close_and_execute() noexcept {
    if (!recording_) return true;
    const HRESULT close_hr = list_->Close();
    recording_ = false;
    if (FAILED(close_hr) && verbose())
        std::printf("[dx] list close failed 0x%08lX\n", static_cast<unsigned long>(close_hr));
    ID3D12CommandList* lists[] = {list_.Get()};
    ++submits;
    queue_->ExecuteCommandLists(1, lists);
    const HRESULT reason = device_->GetDeviceRemovedReason();
    if (FAILED(reason) && verbose())
        std::printf("[dx] device already removed at execute: 0x%08lX\n",
                    static_cast<unsigned long>(reason));
    ++fence_value_;
    queue_->Signal(fence_.Get(), fence_value_);
    in_flight_ = true;
    return true;
}

bool Core::wait() noexcept {
    if (!in_flight_) return true;
    ++waits;
    if (device_) {
        const HRESULT reason = device_->GetDeviceRemovedReason();
        if (reason != S_OK) {
            static bool reported = false;
            if (!reported) {
                reported = true;
                std::printf("[dx] device removed (0x%08lX) after %llu dispatches\n",
                            static_cast<unsigned long>(reason),
                            static_cast<unsigned long long>(dispatches));
                std::fflush(stdout);
            }
        }
    }
    if (fence_->GetCompletedValue() < fence_value_) {
        fence_->SetEventOnCompletion(fence_value_, event_);
        const auto t0 = now_us();
        const DWORD r = WaitForSingleObject(event_, 20000);
        fence_us += now_us() - t0;
        if (r != WAIT_OBJECT_0) {
            // 20 s is far beyond any legitimate dispatch on these kernels; treat
            // it as a lost device rather than silently returning stale data.
            const HRESULT reason = device_ ? device_->GetDeviceRemovedReason() : E_FAIL;
            std::printf("[dx] fence wait timed out (reason 0x%08lX)\n",
                        static_cast<unsigned long>(reason));
            return false;
        }
    }
    in_flight_ = false;
    return true;
}

ID3D12PipelineState* pipeline(const void* code, std::size_t size, const char* name) noexcept {
    static std::unordered_map<const void*, ComPtr<ID3D12PipelineState>> cache;
    if (!code || !size) return nullptr;
    auto it = cache.find(code);
    if (it != cache.end()) return it->second.Get();

    Core& core = Core::get();
    D3D12_COMPUTE_PIPELINE_STATE_DESC desc{};
    desc.pRootSignature = nullptr;
    desc.CS.pShaderBytecode = code;
    desc.CS.BytecodeLength = size;
    desc.NodeMask = 0;
    desc.CachedPSO = {};
    desc.Flags = D3D12_PIPELINE_STATE_FLAG_NONE;

    // The root signature lives in Core; fetch it through a fresh call so this
    // helper does not need friendship.
    ID3D12PipelineState* pso = nullptr;
    if (!core.create_pso(desc, &pso)) {
        if (verbose()) std::printf("[dx] PSO '%s' rejected by the device\n", name ? name : "?");
        return nullptr;
    }
    cache[code] = pso;
    return pso;
}

}  // namespace zen::dx
