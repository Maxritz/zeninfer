#if defined(ZEN_HAS_DSTORAGE)

#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include <windows.h>
#include <d3d12.h>
#include <dstorage.h>
#include <wrl/client.h>

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <thread>

namespace zen::d3d12 {
namespace {
using Microsoft::WRL::ComPtr;

constexpr std::uint64_t kChunkBytes = 16ull << 20;
constexpr auto kTimeout = std::chrono::seconds(10);

ComPtr<ID3D12Resource> create_upload_buffer(ID3D12Device* device) {
    D3D12_HEAP_PROPERTIES heap{};
    heap.Type = D3D12_HEAP_TYPE_GPU_UPLOAD;
    heap.CPUPageProperty = D3D12_CPU_PAGE_PROPERTY_UNKNOWN;
    heap.MemoryPoolPreference = D3D12_MEMORY_POOL_UNKNOWN;
    heap.CreationNodeMask = 1;
    heap.VisibleNodeMask = 1;

    D3D12_RESOURCE_DESC desc{};
    desc.Dimension = D3D12_RESOURCE_DIMENSION_BUFFER;
    desc.Width = kChunkBytes;
    desc.Height = 1;
    desc.DepthOrArraySize = 1;
    desc.MipLevels = 1;
    desc.Format = DXGI_FORMAT_UNKNOWN;
    desc.SampleDesc.Count = 1;
    desc.Layout = D3D12_TEXTURE_LAYOUT_ROW_MAJOR;

    ComPtr<ID3D12Resource> resource;
    if (FAILED(device->CreateCommittedResource(&heap, D3D12_HEAP_FLAG_NONE, &desc,
                                               D3D12_RESOURCE_STATE_COMMON, nullptr,
                                               IID_PPV_ARGS(&resource)))) {
        return {};
    }
    return resource;
}
}  // namespace

// Diagnostic only: reads the requested file span into a mapped GPU_UPLOAD buffer and
// reports bytes/time for that standalone transfer. It does not produce or populate model
// weights, and is intentionally not called by upload_weights(). A failed/timeout chunk
// invalidates the entire measurement; output counters remain zero rather than claiming a
// partial read as a successful bandwidth sample.
bool dstorage_measure_file(void* device_ptr, const wchar_t* path, std::uint64_t file_bytes,
                           std::uint64_t* bytes_read, std::uint64_t* elapsed_us) noexcept {
    if (bytes_read) *bytes_read = 0;
    if (elapsed_us) *elapsed_us = 0;
    if (!device_ptr || !path || !path[0] || !file_bytes || !bytes_read || !elapsed_us) {
        return false;
    }
    auto* device = static_cast<ID3D12Device*>(device_ptr);

    IDStorageFactory* factory_raw = nullptr;
    if (FAILED(DStorageGetFactory(IID_PPV_ARGS(&factory_raw))) || !factory_raw) return false;
    ComPtr<IDStorageFactory> factory;
    factory.Attach(factory_raw);

    IDStorageFile* file_raw = nullptr;
    if (FAILED(factory->OpenFile(path, IID_PPV_ARGS(&file_raw))) || !file_raw) return false;
    ComPtr<IDStorageFile> file;
    file.Attach(file_raw);

    DSTORAGE_QUEUE_DESC queue_desc{};
    queue_desc.SourceType = DSTORAGE_REQUEST_SOURCE_FILE;
    queue_desc.Capacity = DSTORAGE_MIN_QUEUE_CAPACITY;
    queue_desc.Priority = DSTORAGE_PRIORITY_NORMAL;
    queue_desc.Name = "zen standalone measurement";
    queue_desc.Device = device;
    IDStorageQueue* queue_raw = nullptr;
    if (FAILED(factory->CreateQueue(&queue_desc, IID_PPV_ARGS(&queue_raw))) || !queue_raw) {
        return false;
    }
    ComPtr<IDStorageQueue> queue;
    queue.Attach(queue_raw);

    IDStorageStatusArray* status_raw = nullptr;
    if (FAILED(factory->CreateStatusArray(1, "zen standalone measurement",
                                         IID_PPV_ARGS(&status_raw))) || !status_raw) {
        queue->Close();
        return false;
    }
    ComPtr<IDStorageStatusArray> status;
    status.Attach(status_raw);

    auto destination = create_upload_buffer(device);
    void* mapped = nullptr;
    if (!destination || FAILED(destination->Map(0, nullptr, &mapped))) {
        queue->Close();
        return false;
    }

    const auto start = std::chrono::steady_clock::now();
    std::uint64_t offset = 0;
    bool success = true;
    while (offset < file_bytes) {
        const UINT32 bytes = static_cast<UINT32>(std::min(kChunkBytes, file_bytes - offset));
        DSTORAGE_REQUEST request{};
        request.Options.SourceType = DSTORAGE_REQUEST_SOURCE_FILE;
        request.Options.DestinationType = DSTORAGE_REQUEST_DESTINATION_BUFFER;
        request.Source.File.Source = file.Get();
        request.Source.File.Offset = offset;
        request.Source.File.Size = bytes;
        request.Destination.Buffer.Resource = destination.Get();
        request.Destination.Buffer.Offset = 0;
        request.Destination.Buffer.Size = bytes;
        request.UncompressedSize = bytes;
        queue->EnqueueRequest(&request);
        queue->EnqueueStatus(status.Get(), 0);
        queue->Submit();

        const auto request_start = std::chrono::steady_clock::now();
        bool complete = false;
        while (std::chrono::steady_clock::now() - request_start < kTimeout) {
            if (status->IsComplete(0)) {
                complete = true;
                break;
            }
            std::this_thread::yield();
        }
        if (!complete || FAILED(status->GetHResult(0))) {
            success = false;
            break;
        }
        offset += bytes;
    }
    const auto duration = std::chrono::duration_cast<std::chrono::microseconds>(
        std::chrono::steady_clock::now() - start).count();

    if (!success) {
        // Close guarantees the failed/timed-out queue will not keep writing the mapped
        // destination as it is unmapped and released below.
        queue->Close();
        destination->Unmap(0, nullptr);
        return false;
    }

    destination->Unmap(0, nullptr);
    queue->Close();
    *bytes_read = offset;
    *elapsed_us = static_cast<std::uint64_t>(duration);
    return true;
}

}  // namespace zen::d3d12

#endif  // ZEN_HAS_DSTORAGE
