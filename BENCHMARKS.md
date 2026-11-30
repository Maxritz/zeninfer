# Benchmarks

Measured 2026-11-08 at zeninfer revision `45c813f`
("Port remaining GGUF families and switch perf gates to sensible defaults")
plus the residency warm-up change (see "Defaults" below) on AMD Ryzen 9 5900XT
(16 cores / 32 threads, 3.3 GHz,
DDR4 ≈ 51 GB/s peak) and AMD Radeon RX 9070 XT (RDNA4, GDDR6 ≈ 614 GB/s,
D3D12.1, ReBAR live). All runs use `zen_sherlock model.gguf 32 8`
(prefill 32 tokens, decode 8 tokens) unless noted. Weight upload, quant repack
and heap/PSO creation are one-time per process and now happen in `load()`, so
`zen_generate_ids` first-run prefill no longer contains them.

`zen_sherlock` warms the model once (page cache + VRAM residency) before
measuring, so its prefill number is the steady-state figure. Its decode wall
re-runs the 32-token prompt through the prefix cache — true per-token decode
is the `zen_generate_ids` `decode_ms` / steps figure, quoted below where it
differs. Route proof: `ZEN_QGEMM_TRACE=1` prints `[qgemm] gemv gpu_try=N
gpu_ok=N` / `cpu_avx2=N` at exit.

## Warm (resident) steady state

| Model | Backend | Prefill | Decode |
|---|---|---|---|
| Qwen3-4B Q8_0 (4.0 GB) | CPU `ZEN_BACKEND=cpu` | 446 ms · 72 tok/s | 145 ms/token · 6.9 tok/s |
| Qwen3-4B Q8_0 | GPU (default) | 113 ms · 283 tok/s | 10.1 ms/token · 99 tok/s |
| Qwen3-8B Q4_K_M (~5.5 GB) | CPU `ZEN_BACKEND=cpu` | 913 ms · 35 tok/s | 323 ms/token · 3.1 tok/s |
| Qwen3-8B Q4_K_M | GPU, K-quant default-on | 367 ms · 87 tok/s | 99 ms/token · 10.1 tok/s |
| Llama-3.2-1B Q8_0 | CPU | 76 ms · 421 tok/s | 53 ms/token · 18.8 tok/s |
| Llama-3.2-1B Q8_0 | GPU | 41 ms · 785 tok/s | 9 ms/token · 107 tok/s |
| Phi-4-reasoning-plus Q3_K_M | CPU / GPU | 1735 ms / 1743 ms · 18 tok/s | 508 / 512 ms/token · 2.0 tok/s |
| DeepSeek-Coder-V2-Lite Q4_K_M | CPU | 3315 ms · 9.7 tok/s | 599 ms/token · 1.7 tok/s |
| GLM-4.7-Flash Q4_K_M | CPU / GPU | 7665 / 7660 ms · 4.2 tok/s | 1456 / 1415 ms/token · 0.7 tok/s |
| K2-Horizon-36B MoVA Q4_K_M | CPU / GPU | 6300 / 5984 ms · 5 tok/s | 1164 / 1132 ms/token · 0.9 tok/s |
| flint-q4_1 (MoE 256 experts) | CPU | 9866 ms / 8 tokens · 0.8 tok/s | ~203 ms/token · 4.9 tok/s |

## Cold start (`zen_generate_ids`, first run)

The warm-up path (default) charges residency to `load`, so the first
generation measures the same prefill as steady state:

| Model | Backend | Load (incl. warm-up) | Prefill (32 tok) | Decode (per token) |
|---|---|---|---|---|
| Qwen3-4B Q8_0 | CPU (MinGW) | 1754 ms | 453 ms · 71 tok/s | ~145 ms · 6.9 tok/s |
| Qwen3-4B Q8_0 | GPU (default) | 2214 ms | 118 ms · 273 tok/s | 10.1 ms · 99 tok/s |

Without warm-up (`ZEN_WARMUP=0`) the same GPU first run reports
`prefill_ms=921` (35 tok/s) and `upload_ms=667 alloc_ms=399 repack_ms=217`:
that 921 ms is residency setup, not prefill — runs 2+ show `upload_ms=0`
`alloc_ms=0` `repack_ms=0` and 113 ms prefill.

GPU tokens are greedy-identical to CPU on these runs (e.g. Qwen3-4B:
`198,75902,198,67512,198,698,785,914` on both backends).

## DirectStorage vs mmap file read (`ZEN_DSTORAGE=1`)

The comparable question for wiring DirectStorage is the one the loader actually asks:
get the file's bytes into host memory, where the mmap/repack path starts. Both legs of
this diagnostic therefore fill the *same* reusable 64 MiB host buffer, 16 MiB at a time,
over the complete file; mapping, DirectStorage queue/file setup, allocation and the
checksum that proves both paths saw identical bytes are all outside the timings. Three
passes alternate order to cancel warm-up bias.

On Llama-3.2-1B-Instruct Q8_0 (1259 MiB), four runs:

| Path | Rate |
|---|---|
| mmap → host buffer (`memcpy`) | **12.62–12.72 GB/s** (103.8–104.6 ms) |
| DirectStorage → host buffer | **4.72–4.74 GB/s** (278.5–280.1 ms) |

DirectStorage was **~2.7x slower** than the warm-cache mmap copy into the same
destination, so it is not worth wiring into the loader on this evidence: its GPU-side
advantage needs a GPU destination, and the loader's staging copy starts from host memory
that the mapping already fills faster.

An earlier file→`GPU_UPLOAD` variant measured 4.94–5.04 GB/s, and a repeat 3.63–3.65 GB/s.
Those fill a ReBAR upload heap and are **not** comparable to `upload_ms`, which also covers
repacking, D3D12 staging transfers and residency setup; they are not weight-load timings.
`file_read_compare` likewise excludes model loading, and the diagnostic is not wired into
weight upload, which still uses the mapped-file/repack path.

## DirectStorage into the ReBAR upload heap (`ZEN_DSTORAGE=1`)

`ZEN_DSTORAGE=1` reads the whole file in 256 MiB chunks straight into a GPU_UPLOAD (ReBAR)
buffer: one queue with the D3D12 device set, every chunk enqueued ahead of a single status
marker, one submit and one wait per pass, two passes reusing the destination. It runs
*before* the model loads so the read is not measuring a file the loader has already
cached. Nothing is repacked.

Llama-3.2-1B-Instruct Q8_0, 1259 MiB, three runs:

| Path | Time | Rate |
|---|---|---|
| DirectStorage -> ReBAR buffer, first pass | 315-321 ms | 4.12-4.19 GB/s |
| DirectStorage -> ReBAR buffer, warm pass | 305-312 ms | 4.23-4.31 GB/s |
| Current upload path (`upload_ms`, complete) | **308-309 ms** | - |
| ...of which repack | 95 ms | |
| ...of which staging copy (`transfer_ms`, 68 ms) | | ~19 GB/s |

The DirectStorage transfer on its own - no repack, no residency bookkeeping - is slower
than the entire current upload path, which does repack. A loader built on it would pay the
read (~315 ms) *and* the repack (~95 ms), around 400-410 ms against today's 308 ms: roughly
30% worse. It is not worth wiring in.

The ceiling is DirectStorage's, not the chunking: 16 MiB chunks gave 3.63-3.65 GB/s, 64 MiB
4.09-4.16, 256 MiB 4.12-4.19, and the warm pass barely improves - it saturates at ~4.2 GB/s
here while a plain `memcpy` from the mapping reaches 12.6 GB/s and the D3D12 staging copy
~19 GB/s. DirectStorage is ~3x off the copy path it would replace, for either destination.

Running the DirectStorage pass first perturbs the loader that follows it: `upload_ms` reads
343-345 ms in that run against 308-309 ms without it (repack 129 ms vs 95 ms), so the
comparison above uses the clean baseline. The upload-heap counters are separate
(`dstorage_upload_bytes` / `_us` / `_warm_us`) and never feed `upload_us`.
`ZEN_DSTORAGE=host` still runs the mmap-vs-host-buffer comparison, `ZEN_DSTORAGE=all` runs
both.

## Defaults that produce these numbers

- D3D12 GPU is **default-on** when a 12.1 device opens; opt out with
  `ZEN_BACKEND=cpu` / `ZEN_D3D12=0`.
- K-quant GPU (`ZEN_D3D12_KQUANT=0` opts out) — without it Q4_K/Q5_K models
  silently run host AVX2 even with the GPU enabled.
- CPU prefill K-block + repack (`ZEN_CPU_Q8_KBLK=0` /
  `ZEN_CPU_Q8_REPACK_KBLK=0` opt out) — Qwen3-4B CPU prefill 923 ms → 457 ms,
  token-identical.
- GPU decode pipeline (`ZEN_D3D12_PIPELINE=0` opts out): all 36 layers in one
  submit+wait per token.
- Residency warm-up (`ZEN_WARMUP=0` opts out): one silent 16-token prefill plus a
  decode step inside `load()`, then the host prefix cache, the device residual
  chain and the device KV cache are reset, so the first request starts warm.
- GPU integer prefill GEMM (`ZEN_D3D12_GEMM_I8=0` opts out) and the layer-fused
  attention+FFN chain that goes with it.
- CPU int8 activations stay **opt-in** (`ZEN_CPU_Q8_ACT=1`): measured slower than
  the exact fp32-activation GEMV on Qwen3-4B Q8_0 decode (1072 ms vs 925 ms for
  8 tokens) and outside the GEMV parity tolerance.
- The fused CPU FFN kernel (`fused_ffn_q8_0_avx2`) was removed: it produced wrong
  token ids and pulled `ComputePool` into `libzen_avx2`, which broke the CPU link.

Reproduce:
`ZEN_MAP_TRACE=0 [ZEN_BACKEND=cpu] zen_sherlock model.gguf 32 8`
