# Pending TODO

Open work left after the near-tie KV parity gate (`7a17341`). Nothing here is
implemented yet; each item names the evidence that would close it.

## Blocked / environment

- [ ] **DirectStorage** — unavailable because Windows Developer Mode is off.
      Agility 1.722.1-preview is rejected with `0x887E0003`, so `D3D12SDKVersion`
      stays 0. Re-check when Developer Mode can be enabled.

## Measurement follow-ups

- [ ] **HeteroMoE roofline CPU/GPU partition** — measure whether splitting
      expert work by the roofline beats the current all-CPU path on this machine
      (14 cores, 32 GB RAM, Intel iGPU, 128 MB VRAM). Close only with a
      wall-clock comparison on the same 16-token decode run.
- [ ] **Device KV sizing / prefetch widening** — deliberately dropped: the
      device path yielded no speedup (`ZEN_D3D12=0` decode 17.8 s vs 16.9 s host).
      Revisit only if a real device-side kernel changes that result.

## Accuracy-traded items (ordered; measure between steps)

- [ ] **Lossless LFU-decay victim selection + per-layer slot budget** in
      `configure_expert_cache`. Do this first because it does not change routing.
- [ ] **CCAMoE-style per-layer slot budget** — only after the eviction work is
      measured, since routing changes conflict with Expert Eviction's finding that
      any faster-than-LRU policy raises NLL by >= 0.067 nats.
- [ ] **GSQ-style re-quantisation of Q2_K experts** — separate accuracy mode.
- [ ] **DeltaNet state compression**, **PickPack**, **RankServe**,
      **Ostinato cross-layer pools** — ranked lower; no measurements yet.

## Paper review remaining

- [ ] Read in full before recommending: **PRISM**, **Dual-Band Attention**,
      **MoE-Context**, **RIVET**, **Scaling Laws**.
- Title-only triage (not yet read) covers the other six papers from the list.

## Notes

- Looped transformer is **not** planned as an engine option: it needs a trained
  looped checkpoint, claims no wall-clock win, and only works at L=2.
- Kraken's RV32I+M emulator is a determinism oracle only, never in a forward
  pass, so it is not on this list.
