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
#include <cstring>
#include <limits>
#include <thread>
#include <vector>

namespace zen::d3d12 {
namespace {
using Microsoft::WRL::ComPtr;

constexpr std::size_t kChunkBytes = std::size_t(16) << 20;
constexpr std::size_t kUploadChunkBytes = std::size_t(256) << 20;

constexpr std::size_t kBatchChunks = 4;
constexpr std::size_t kBufferBytes = kChunkBytes * kBatchChunks;
constexpr unsigned kPasses = 3;
constexpr auto kTimeout = std::chrono::seconds(30);

struct MappedFile {
    HANDLE file{INVALID_HANDLE_VALUE};
    HANDLE mapping{};
    const std::uint8_t* data{};

    ~MappedFile() {
        if (data) UnmapViewOfFile(data);
        if (mapping) CloseHandle(mapping);
        if (file != INVALID_HANDLE_VALUE) CloseHandle(file);
    }
};

bool open_mapping(const wchar_t* path, std::uint64_t required, MappedFile& out) {
    out.file = CreateFileW(path, GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING,
                           FILE_ATTRIBUTE_NORMAL, nullptr);
    if (out.file == INVALID_HANDLE_VALUE) return false;
    LARGE_INTEGER size{};
    if (!GetFileSizeEx(out.file, &size) || size.QuadPart < 0 ||
        static_cast<std::uint64_t>(size.QuadPart) < required) return false;
    out.mapping = CreateFileMappingW(out.file, nullptr, PAGE_READONLY, 0, 0, nullptr);
    if (!out.mapping) return false;
    out.data = static_cast<const std::uint8_t*>(MapViewOfFile(out.mapping, FILE_MAP_READ, 0, 0, 0));
    return out.data != nullptr;
}

// Checked after the timed read so validation work is excluded equally from both paths.
std::uint64_t sample_pages(const std::uint8_t* data, std::size_t bytes) {
    std::uint64_t sum = 0;
    for (std::size_t i = 0; i < bytes; i += 4096) sum += data[i];
    if (bytes) sum += data[bytes - 1];
    return sum;
}

void checksum_batch(const std::uint8_t* buffer, std::size_t bytes, std::uint64_t& checksum) {
    for (std::size_t offset = 0; offset < bytes;) {
        const auto size = std::min(kChunkBytes, bytes - offset);
        checksum += sample_pages(buffer + offset, size);
        offset += size;
    }
}

std::uint64_t read_mmap(const std::uint8_t* source, std::uint8_t* buffer,
                        std::size_t bytes, std::uint64_t& checksum) {
    checksum = 0;
    std::uint64_t elapsed_us = 0;
    for (std::size_t base = 0; base < bytes;) {
        const auto batch_bytes = std::min(kBufferBytes, bytes - base);
        const auto start = std::chrono::steady_clock::now();
        for (std::size_t offset = 0; offset < batch_bytes;) {
            const auto size = std::min(kChunkBytes, batch_bytes - offset);
            std::memcpy(buffer + offset, source + base + offset, size);
            offset += size;
        }
        elapsed_us += static_cast<std::uint64_t>(std::chrono::duration_cast<std::chrono::microseconds>(
            std::chrono::steady_clock::now() - start).count());
        checksum_batch(buffer, batch_bytes, checksum);
        base += batch_bytes;
    }
    return elapsed_us;
}

bool read_dstorage(IDStorageQueue* queue, IDStorageStatusArray* status, IDStorageFile* file,
                   std::uint8_t* buffer, std::size_t bytes, std::uint64_t& elapsed_us,
                   std::uint64_t& checksum) {
    elapsed_us = 0;
    checksum = 0;
    for (std::size_t base = 0; base < bytes;) {
        const auto batch_bytes = std::min(kBufferBytes, bytes - base);
        const auto requests = (batch_bytes + kChunkBytes - 1) / kChunkBytes;
        const auto start = std::chrono::steady_clock::now();
        for (std::size_t i = 0; i < requests; ++i) {
            const auto offset = base + i * kChunkBytes;
            const auto size = static_cast<UINT32>(std::min(kChunkBytes, bytes - offset));
            DSTORAGE_REQUEST request{};
            request.Options.SourceType = DSTORAGE_REQUEST_SOURCE_FILE;
            request.Options.DestinationType = DSTORAGE_REQUEST_DESTINATION_MEMORY;
            request.Source.File.Source = file;
            request.Source.File.Offset = offset;
            request.Source.File.Size = size;
            request.Destination.Memory.Buffer = buffer + i * kChunkBytes;
            request.Destination.Memory.Size = size;
            request.UncompressedSize = size;
            queue->EnqueueRequest(&request);
        }
        queue->EnqueueStatus(status, 0);
        queue->Submit();

        const auto deadline = std::chrono::steady_clock::now() + kTimeout;
        while (!status->IsComplete(0) && std::chrono::steady_clock::now() < deadline) {
            std::this_thread::yield();
        }
        if (!status->IsComplete(0) || FAILED(status->GetHResult(0))) return false;
        elapsed_us += static_cast<std::uint64_t>(std::chrono::duration_cast<std::chrono::microseconds>(
            std::chrono::steady_clock::now() - start).count());
        checksum_batch(buffer, batch_bytes, checksum);
        base += batch_bytes;
    }
    return true;
}
}  // namespace

// Warm-cache standalone comparison of the file-read portion: mmap copies and DirectStorage
// reads each fill the same reusable 64 MiB host buffer while walking the complete file in
// 16 MiB chunks. DirectStorage submits batches of four chunks. Mapping, queue/file setup,
// allocation and checksum validation are outside the timings. Not the model loader itself,
// but a same-bytes/same-destination comparison; no GPU upload heap is involved.
bool dstorage_compare_host_reads(const wchar_t* path, std::uint64_t file_bytes,
                                 std::uint64_t* measured_bytes,
                                 std::uint64_t* mmap_us,
                                 std::uint64_t* dstorage_us) noexcept {
    if (measured_bytes) *measured_bytes = 0;
    if (mmap_us) *mmap_us = 0;
    if (dstorage_us) *dstorage_us = 0;
    if (!path || !path[0] || !file_bytes || !measured_bytes || !mmap_us || !dstorage_us ||
        file_bytes > std::numeric_limits<std::size_t>::max() ||
        file_bytes > std::numeric_limits<std::uint64_t>::max() / kPasses) return false;

    const auto bytes = static_cast<std::size_t>(file_bytes);
    MappedFile mapped;
    if (!open_mapping(path, file_bytes, mapped)) return false;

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
    queue_desc.Name = "zen host-read comparison";
    queue_desc.Device = nullptr;  // null device is required for a memory destination
    IDStorageQueue* queue_raw = nullptr;
    if (FAILED(factory->CreateQueue(&queue_desc, IID_PPV_ARGS(&queue_raw))) || !queue_raw) return false;
    ComPtr<IDStorageQueue> queue;
    queue.Attach(queue_raw);
    IDStorageStatusArray* status_raw = nullptr;
    if (FAILED(factory->CreateStatusArray(1, "zen host-read comparison", IID_PPV_ARGS(&status_raw))) ||
        !status_raw) {
        queue->Close();
        return false;
    }
    ComPtr<IDStorageStatusArray> status;
    status.Attach(status_raw);

    std::vector<std::uint8_t> buffer;
    try {
        buffer.resize(kBufferBytes);
    } catch (...) {
        queue->Close();
        return false;
    }

    std::uint64_t mmap_total = 0, ds_total = 0;
    std::uint64_t expected_checksum = 0;
    bool have_checksum = false;
    for (unsigned pass = 0; pass < kPasses; ++pass) {
        std::uint64_t mm_sum = 0, ds_sum = 0, ds_us = 0;
        std::uint64_t mm_us = 0;
        const bool mmap_first = (pass % 2) == 0;
        if (mmap_first) {
            mm_us = read_mmap(mapped.data, buffer.data(), bytes, mm_sum);
            if (!read_dstorage(queue.Get(), status.Get(), file.Get(), buffer.data(), bytes, ds_us, ds_sum)) {
                queue->Close();
                return false;
            }
        } else {
            if (!read_dstorage(queue.Get(), status.Get(), file.Get(), buffer.data(), bytes, ds_us, ds_sum)) {
                queue->Close();
                return false;
            }
            mm_us = read_mmap(mapped.data, buffer.data(), bytes, mm_sum);
        }
        if (mm_sum != ds_sum || (have_checksum && mm_sum != expected_checksum)) {
            queue->Close();
            return false;
        }
        expected_checksum = mm_sum;
        have_checksum = true;
        mmap_total += mm_us;
        ds_total += ds_us;
    }
    queue->Close();
    *measured_bytes = file_bytes * kPasses;
    *mmap_us = mmap_total;
    *dstorage_us = ds_total;
    return mmap_total && ds_total;
}

namespace {
// GPU-visible (ReBAR) destination for the upload-heap leg. This is the same heap the
// weight staging copy lands in, so the timing answers "how fast can the file reach VRAM"
// rather than "how fast can the file reach RAM".
ComPtr<ID3D12Resource> create_rebar_buffer(ID3D12Device* device, std::uint64_t bytes) {
    D3D12_HEAP_PROPERTIES heap{};
    heap.Type = D3D12_HEAP_TYPE_GPU_UPLOAD;
    heap.CreationNodeMask = 1;
    heap.VisibleNodeMask = 1;

    D3D12_RESOURCE_DESC desc{};
    desc.Dimension = D3D12_RESOURCE_DIMENSION_BUFFER;
    desc.Width = bytes;
    desc.Height = 1;
    desc.DepthOrArraySize = 1;
    desc.MipLevels = 1;
    desc.Format = DXGI_FORMAT_UNKNOWN;
    desc.SampleDesc.Count = 1;
    desc.Layout = D3D12_TEXTURE_LAYOUT_ROW_MAJOR;

    ComPtr<ID3D12Resource> out;
    if (FAILED(device->CreateCommittedResource(&heap, D3D12_HEAP_FLAG_NONE, &desc,
                                               D3D12_RESOURCE_STATE_COMMON, nullptr,
                                               IID_PPV_ARGS(&out)))) {
        return {};
    }
    return out;
}

// One pass over the file: every chunk enqueued, one status marker behind them, one submit,
// one wait. Batching the whole file keeps the device busy for the entire transfer instead of
// paying a submit/wait round trip per chunk; the queue capacity bounds how far that scales.
bool read_file_into_resource(IDStorageQueue* queue, IDStorageStatusArray* status,
                             IDStorageFile* file, ID3D12Resource* destination,
                             std::uint64_t bytes, std::uint64_t& elapsed_us) {
    elapsed_us = 0;
    const auto chunks = (bytes + kUploadChunkBytes - 1) / kUploadChunkBytes;
    if (chunks > DSTORAGE_MAX_QUEUE_CAPACITY) return false;  // needs a staged loop; not hit here

    const auto start = std::chrono::steady_clock::now();
    for (std::uint64_t offset = 0; offset < bytes;) {
        const auto size = static_cast<UINT32>(
            std::min<std::uint64_t>(kUploadChunkBytes, bytes - offset));
        DSTORAGE_REQUEST request{};
        request.Options.SourceType = DSTORAGE_REQUEST_SOURCE_FILE;
        request.Options.DestinationType = DSTORAGE_REQUEST_DESTINATION_BUFFER;
        request.Source.File.Source = file;
        request.Source.File.Offset = offset;
        request.Source.File.Size = size;
        request.Destination.Buffer.Resource = destination;
        request.Destination.Buffer.Offset = offset;
        request.Destination.Buffer.Size = size;
        request.UncompressedSize = size;
        queue->EnqueueRequest(&request);
        offset += size;
    }
    queue->EnqueueStatus(status, 0);
    queue->Submit();

    const auto deadline = std::chrono::steady_clock::now() + kTimeout;
    while (!status->IsComplete(0) && std::chrono::steady_clock::now() < deadline) {
        std::this_thread::yield();
    }
    if (!status->IsComplete(0) || FAILED(status->GetHResult(0))) return false;
    elapsed_us = static_cast<std::uint64_t>(std::chrono::duration_cast<std::chrono::microseconds>(
        std::chrono::steady_clock::now() - start).count());
    return true;
}
}  // namespace

// Standalone measurement of the upload-heap leg: DirectStorage reads the file in 64 MiB
// chunks straight into a ReBAR GPU_UPLOAD buffer, twice, reusing the destination. The first
// pass is the load-time figure; the second shows the sustained rate once the queue and
// destination are warm. Nothing is repacked, so this is a lower bound for any loader built
// on it, not a replacement for the current mapped-file/repack path.
bool dstorage_read_upload_heap(void* device_ptr, const wchar_t* path, std::uint64_t file_bytes,
                               std::uint64_t* bytes_read, std::uint64_t* first_us,
                               std::uint64_t* second_us) noexcept {
    if (bytes_read) *bytes_read = 0;
    if (first_us) *first_us = 0;
    if (second_us) *second_us = 0;
    if (!device_ptr || !path || !path[0] || !file_bytes || !bytes_read || !first_us ||
        !second_us || file_bytes > std::numeric_limits<std::size_t>::max()) return false;
    auto* device = static_cast<ID3D12Device*>(device_ptr);

    IDStorageFactory* factory_raw = nullptr;
    if (FAILED(DStorageGetFactory(IID_PPV_ARGS(&factory_raw))) || !factory_raw) return false;
    ComPtr<IDStorageFactory> factory;
    factory.Attach(factory_raw);
    // A request may not exceed the staging buffer size when the destination needs staging.
    factory->SetStagingBufferSize(static_cast<UINT32>(kUploadChunkBytes));

    IDStorageFile* file_raw = nullptr;
    if (FAILED(factory->OpenFile(path, IID_PPV_ARGS(&file_raw))) || !file_raw) return false;
    ComPtr<IDStorageFile> file;
    file.Attach(file_raw);

    DSTORAGE_QUEUE_DESC queue_desc{};
    queue_desc.SourceType = DSTORAGE_REQUEST_SOURCE_FILE;
    queue_desc.Capacity = DSTORAGE_MAX_QUEUE_CAPACITY;
    queue_desc.Priority = DSTORAGE_PRIORITY_NORMAL;
    queue_desc.Name = "zen upload-heap measurement";
    queue_desc.Device = device;  // required for a GPU resource destination
    IDStorageQueue* queue_raw = nullptr;
    if (FAILED(factory->CreateQueue(&queue_desc, IID_PPV_ARGS(&queue_raw))) || !queue_raw) return false;
    ComPtr<IDStorageQueue> queue;
    queue.Attach(queue_raw);

    IDStorageStatusArray* status_raw = nullptr;
    if (FAILED(factory->CreateStatusArray(1, "zen upload-heap measurement",
                                         IID_PPV_ARGS(&status_raw))) || !status_raw) {
        queue->Close();
        return false;
    }
    ComPtr<IDStorageStatusArray> status;
    status.Attach(status_raw);

    auto destination = create_rebar_buffer(device, file_bytes);
    if (!destination) {
        queue->Close();
        return false;
    }

    const bool ok = read_file_into_resource(queue.Get(), status.Get(), file.Get(),
                                            destination.Get(), file_bytes, *first_us) &&
                    read_file_into_resource(queue.Get(), status.Get(), file.Get(),
                                            destination.Get(), file_bytes, *second_us);
    queue->Close();
    if (!ok) return false;
    *bytes_read = file_bytes;
    return true;
}

}  // namespace zen::d3d12

#endif  // ZEN_HAS_DSTORAGE
