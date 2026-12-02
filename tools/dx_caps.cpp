// Prints what the Direct3D 12 backend will use on this machine: the selected
// adapter, the device tier, and every capability the kernels select on. Run this
// first when a build behaves differently than expected on a new laptop.
#include "zen/dx_capabilities.h"

#include <cstdio>

int main() {
    const zen::dx::Caps& caps = zen::dx::caps();
    if (!caps.available) {
        std::fprintf(stderr, "no usable Direct3D 12 device: %s\n", caps.notes);
        return 1;
    }
    zen::dx::print_report(stdout);
    std::printf("\nmemory policy: %s\n",
                zen::dx::zero_copy_memory()
                    ? "zero-copy (CPU writes land in the memory the GPU reads)"
                    : "staged (device-local weights, copy queue uploads)");
    if (caps.npu) {
        std::printf("npu: %s present; this backend keeps matrix work on the GPU and "
                    "leaves the NPU for a future execution provider\n",
                    caps.npu_name);
    }
    return 0;
}
