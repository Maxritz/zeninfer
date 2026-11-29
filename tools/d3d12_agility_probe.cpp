// Initialises the D3D12 backend with no model, so the agility test can exercise the
// device-open failure path on its own. The diagnosis is the backend's, printed
// unmodified; this only turns its verdict into an exit code.
#include <zen/d3d12_backend.h>

#include <cstdio>

int main() {
    const bool ok = zen::d3d12::init();
    std::printf("d3d12 init=%s\n", ok ? "ok" : "failed");
    std::fflush(stdout);
    return ok ? 0 : 1;
}
