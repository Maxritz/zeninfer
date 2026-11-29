// Initialises the D3D12 backend with no model, so a test can exercise the device-open
// failure path on its own. Prints the exported Agility version and exits non-zero when
// the backend cannot come up; the failure report itself is the backend's, unmodified.
#include <zen/d3d12_backend.h>

#include <cstdio>

int main() {
    const bool ok = zen::d3d12::init();
    const zen::d3d12::AdapterInfo* adapter = zen::d3d12::info();
    std::printf("d3d12 init=%s exported_agility=%u\n", ok ? "ok" : "failed",
                adapter ? adapter->agility_sdk_version : 0u);
    std::fflush(stdout);
    return ok ? 0 : 1;
}
