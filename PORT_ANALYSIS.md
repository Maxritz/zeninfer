# ZenInfer port to this laptop (Intel Core Ultra 5 235U)

## Hardware profile
- CPU: Intel Core Ultra 5 235U, 12 cores / 14 logical threads, max 2.0 GHz base (turbo higher)
- RAM: ~31.5 GB
- GPU: Intel integrated graphics, feature level 12.2, 128 MB dedicated VRAM, ~18 GB shared system memory (UMA)
- NPU: Intel AI Boost (OpenVINO 2026.5.1 runtime installed under "vinotoolkit")
- OS: Windows 11 25H2 (build 26200)
- Toolchain: MSVC 19.53 (VS 2026 BuildTools), CMake 4.3, Ninja, Windows SDK 10.0.28000.0
- DirectX: D3D12 inbox runtime 12.2 + Agility SDK 1.722 (dxstuff), DirectStorage 1.4 (dxstuff), DXC 10.0.28000

## What already works on this laptop
- CPU path (AVX2/FMA3): builds and runs, ~558 tok/s decode on Tiny-LLM Q4_K_M.
- D3D12 device opens on the Intel integrated adapter (12.2) using the inbox runtime.
- DirectStorage SDK available and linkable (ZEN_HAS_DSTORAGE=1).
- OpenVINO 2026.5.1 runtime with CPU/GPU/NPU plugins and a GGUF frontend DLL.

## Changes made (local, uncommitted)
- AVX-VNNI detection + int8 GEMV kernel added (kernels/avx2.cpp, cpu_features.cpp) for the opt-in int8 path (ZEN_CPU_Q8_ACT=1).
1. `src/backends/d3d12/agility_export.cpp`: set D3D12SDKVersion=0 (inbox runtime). Agility 1.722 returns D3D12_ERROR_INVALID_REDIST on this driver stack, so the inbox runtime is used. GPU upload heaps (ReBAR) report unsupported; residency uses the heap-based budget, which is correct for UMA.
2. `src/backends/d3d12/d3d12_backend.cpp`: enumerate the first hardware adapter instead of passing nullptr to D3D12CreateDevice (more robust on this driver).
3. `src/adapters/dense_transformer_runtime.cpp`: provide no-op fallbacks for `tensor_is_q8`, `kquant_matrix`, `repack_q8_enabled` when ZEN_HAS_D3D12 is off, so the CPU-only build links.
4. `CMakeLists.txt`: compile the missing `flash_attention_keys64` shader (head_dim 64 path).
5. Build configuration: `build-dx12` configured with Agility dir + DirectStorage dir + DXC from Windows Kits.

## Status of the D3D12 prefill path on this hardware
The D3D12 prefill chain (fused attention front + ffn_prefill_fused) produces non-finite values on this integrated GPU and is not yet usable. Decode via D3D12 is not exercised by the current test binary. CPU path is the reliable, fast path today (~558 tok/s decode on Tiny-LLM Q4_K_M, 1689 tok/s prefill).

## Porting plan
### A. CPU (done)
- AVX2/FMA3 kernels selected at runtime; scalar fallback present.
- Keep -DZEN_BUILD_AVX2=ON.

### B. DirectX 12 (partial)
- Device opens, residency budget works.
- Prefill fused path needs investigation on Intel (likely a shader precision/NaN issue in ffn_prefill_fused or flash_attention). Next: run zen_d3d12_parity / flash_parity tools on this adapter to isolate.
- Keep D3D12 opt-in (ZEN_BUILD_D3D12=ON) but default backend selection to CPU until prefill is fixed.

### C. OpenVINO (new, not integrated)
- OpenVINO 2026.5.1 is installed with CPU/GPU/NPU plugins and a GGUF frontend.
- Integration option 1: add an OpenVINO-backed ModelRuntime adapter that converts GGUF -> OpenVINO IR at load time and runs on CPU/GPU/NPU. This gives NPU offload for supported ops but requires mapping zen's quant types to OpenVINO.
- Integration option 2: keep zeninfer for CPU/D3D12 and use OpenVINO only for NPU experiments via a separate tool.
- Minimum-RAM/VRAM: OpenVINO supports mmap + dynamic shapes; combine with zen's file-backed mmap.

### D. DirectStorage (enabled, not yet used for weights)
- ZEN_HAS_DSTORAGE=1. Currently only standalone measurement. Wire dstorage reads into the loader for GGUF tensor upload (model load/unload speed) as the next step, especially for MoE expert streaming.

### E. Disk-based model streaming for MoE (planned)
- Keep expert weights on disk, stream per-token/per-layer via DirectStorage into a small VRAM/RAM cache.
- Zen already excludes expert stacks from Q8 repack; reuse that gate.
- Need: an LRU cache + async prefetch in the MoE adapter, plus residency budget checks.

## Next actions
1. Fix D3D12 prefill NaN on Intel (run parity tools).
2. Add OpenVINO backend adapter (start with CPU plugin, then GPU/NPU).
3. Wire DirectStorage into GGUF tensor loading.
4. Implement MoE expert streaming with disk-backed cache.
