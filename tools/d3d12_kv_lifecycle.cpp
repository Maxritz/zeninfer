#include "zen/d3d12_backend.h"

#include <cstdio>

int main() {
    constexpr std::size_t layers = 2;
    constexpr std::size_t context = 8;
    constexpr std::size_t kv_heads = 1;
    constexpr std::size_t head_dim = 64;

    if (!zen::d3d12::init()) {
        std::puts("SKIP: D3D12 device unavailable");
        return 77;
    }
    if (!zen::d3d12::kv_cache_configure(layers, context, kv_heads, head_dim)) {
        std::puts("FAIL: initial KV-cache configuration");
        zen::d3d12::shutdown();
        return 1;
    }
    if (!zen::d3d12::kv_cache_ready(layers, kv_heads, head_dim)) {
        std::puts("FAIL: configured KV cache not reported ready");
        zen::d3d12::shutdown();
        return 1;
    }

    zen::d3d12::shutdown();
    if (zen::d3d12::kv_cache_ready(layers, kv_heads, head_dim)) {
        std::puts("FAIL: KV-cache readiness survived shutdown");
        return 1;
    }

    if (!zen::d3d12::init()) {
        std::puts("FAIL: D3D12 backend did not reinitialize after shutdown");
        return 1;
    }
    if (zen::d3d12::kv_cache_ready(layers, kv_heads, head_dim)) {
        std::puts("FAIL: old KV-cache readiness returned after backend reinitialization");
        zen::d3d12::shutdown();
        return 1;
    }
    if (!zen::d3d12::kv_cache_configure(layers, context, kv_heads, head_dim) ||
        !zen::d3d12::kv_cache_ready(layers, kv_heads, head_dim)) {
        std::puts("FAIL: KV-cache readiness not restored by fresh configuration");
        zen::d3d12::shutdown();
        return 1;
    }

    zen::d3d12::shutdown();
    if (zen::d3d12::kv_cache_ready(layers, kv_heads, head_dim)) {
        std::puts("FAIL: KV-cache readiness survived second shutdown");
        return 1;
    }
    std::puts("PASS: KV-cache readiness clears on shutdown and returns only after reconfiguration");
    return 0;
}
