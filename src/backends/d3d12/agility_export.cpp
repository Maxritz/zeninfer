// DirectX Agility SDK activation.
//
// The D3D12 loader looks for two exported symbols in the *executable* (not in a DLL)
// before it creates a device. If D3D12SDKVersion is present it loads D3D12Core.dll
// from the directory named by D3D12SDKPath instead of using the inbox runtime, which
// is what makes D3D12_OPTIONS16 (GPU upload heaps / ReBAR) and enhanced barriers
// available.
//
// These live in a static library, so the object is only linked into an executable if
// something references it. d3d12_backend.cpp calls agility_version(), which both
// keeps the object alive in every executable that links zen_core and lets the backend
// report which runtime is actually loaded.
extern "C" {

// 0 == inbox runtime: the OS's D3D12Core.dll is what creates the device.
//
// Measured on this machine (Windows 11 26100, Intel Xe iGPU, staged redist
// Microsoft.Direct3D.D3D12 1.722.1-preview, whose D3D12Core.dll reports 722):
// exporting 722, with that DLL beside the exe and in a D3D12/ subdirectory, makes
// D3D12CreateDevice fail with 0x887E0003 D3D12_ERROR_INVALID_REDIST and D3D12Core
// is never loaded - so the preview redist is rejected by this OS/driver pair. The
// inbox runtime reports 616 and creates the device, which is why 0 is the default.
// Set this to the staged package's version only after checking that the pin loads:
//   zen_dx_caps  -> "runtimes : D3D12Core=<path> ... agility=<n>"
// The export also makes the backend report which runtime a run actually used.
__declspec(dllexport) extern const unsigned int D3D12SDKVersion = 0;

// Relative to the executable.
__declspec(dllexport) extern const char* D3D12SDKPath = ".\\";

}  // extern "C"

namespace zen::d3d12 {

// Pulled in by the backend so the linker cannot discard this translation unit.
unsigned agility_version() noexcept { return D3D12SDKVersion; }

}  // namespace zen::d3d12
