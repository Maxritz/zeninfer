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

// 0 == inbox runtime (Intel integrated driver path on this laptop). Agility 1.722
// fails D3D12CreateDevice with D3D12_ERROR_INVALID_REDIST when loaded after the
// system d3d12.dll, so use the inbox runtime here.
__declspec(dllexport) extern const unsigned int D3D12SDKVersion = 0;

// Relative to the executable.
__declspec(dllexport) extern const char* D3D12SDKPath = ".\\";

}  // extern "C"

namespace zen::d3d12 {

// Pulled in by the backend so the linker cannot discard this translation unit.
unsigned agility_version() noexcept { return D3D12SDKVersion; }

}  // namespace zen::d3d12
