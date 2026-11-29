#!/usr/bin/env python3
"""Write a deterministic Q8_0 GGUF fixture with Llama-family tensor names.

Why this exists: performance work needs the *production* code paths (Q8_0 kernels,
fused attention front, decode pipeline), and those only engage for Q8_0 weights with
real layer/head geometry. The repository ships only a tiny F32 fixture, which fails
those gates and never reaches them. Weight values are irrelevant to throughput, so a
synthetic file with the right shapes and dtype measures the real kernels without
needing a trained checkpoint.

This is a benchmark fixture, not a model: do not claim accuracy or parity from it.

Usage:
  python scripts/make_synth_q8_gguf.py out.gguf --preset tiny      # fast smoke test
  python scripts/make_synth_q8_gguf.py out.gguf --preset llama-1b  # target geometry

Preset llama-1b matches Llama-3.2-1B: 16 layers, E=2048, H=32, KH=8, D=64, F=8192,
vocab 128256, rope theta 500000, rms eps 1e-5.
"""

import argparse
import struct

# ggml type ids
F32 = 0
Q8_0 = 8
Q8_0_BLOCK = 34  # fp16 scale + 32 int8


class Writer:
    def __init__(self):
        self.b = bytearray()
        self.kv_count = 0

    def u32(self, v):
        self.b += struct.pack("<I", v)

    def u64(self, v):
        self.b += struct.pack("<Q", v)

    def f32(self, v):
        self.b += struct.pack("<f", v)

    def string(self, s):
        raw = s.encode("utf-8")
        self.u64(len(raw))
        self.b += raw

    def kv_u32(self, key, v):
        self.kv_count += 1
        self.string(key)
        self.u32(4)
        self.u32(v)

    def kv_f32(self, key, v):
        self.kv_count += 1
        self.string(key)
        self.u32(6)
        self.f32(v)

    def kv_str(self, key, v):
        self.kv_count += 1
        self.string(key)
        self.u32(8)
        self.string(v)

    def kv_str_array(self, key, items):
        self.kv_count += 1
        self.string(key)
        self.u32(9)
        self.u32(8)          # element type: string
        self.u64(len(items))
        for it in items:
            self.string(it)

    def kv_u32_array(self, key, items):
        self.kv_count += 1
        self.string(key)
        self.u32(9)
        self.u32(4)          # element type: u32
        self.u64(len(items))
        for it in items:
            self.u32(it)


def q8_rows(cols, rows):
    """Byte length of a Q8_0 tensor of `rows` rows of `cols` values."""
    return rows * (cols // 32) * Q8_0_BLOCK


def q8_pattern():
    """One 34-byte Q8_0 block: small positive fp16 scale, bounded int8 payload.

    Keeping the payload non-zero and the scale small keeps the arithmetic in a normal
    range, so the fixture cannot be sped up or slowed down by denormal scale factors.
    """
    scale = struct.pack("<e", 0.02)
    qs = struct.pack("<32b", *[((i % 7) - 3) for i in range(32)])  # int8 in [-3, 3]
    return scale + qs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--preset", choices=["tiny", "llama-1b"], default="tiny")
    ap.add_argument("--layers", type=int, default=None)
    ap.add_argument("--embedding", type=int, default=None)
    ap.add_argument("--heads", type=int, default=None)
    ap.add_argument("--kv-heads", type=int, default=None)
    ap.add_argument("--head-dim", type=int, default=None)
    ap.add_argument("--ffn", type=int, default=None)
    ap.add_argument("--vocab", type=int, default=None)
    args = ap.parse_args()

    if args.preset == "llama-1b":
        cfg = dict(layers=16, embedding=2048, heads=32, kv_heads=8, head_dim=64,
                   ffn=8192, vocab=128256, rope_base=500000.0)
    else:
        cfg = dict(layers=2, embedding=256, heads=8, kv_heads=2, head_dim=32,
                   ffn=1024, vocab=128, rope_base=10000.0)
    for k in ("layers", "embedding", "heads", "kv_heads", "head_dim", "ffn", "vocab"):
        v = getattr(args, k)
        if v is not None:
            cfg[k] = v

    E, L, H, KH, D, F, V = (cfg["embedding"], cfg["layers"], cfg["heads"],
                            cfg["kv_heads"], cfg["head_dim"], cfg["ffn"], cfg["vocab"])
    QW, KW = H * D, KH * D

    # (name, columns, rows, type)
    tensors = [("token_embd.weight", E, V, Q8_0), ("output_norm.weight", E, 1, F32),
               ("output.weight", E, V, Q8_0)]
    for l in range(L):
        p = f"blk.{l}."
        tensors += [
            (p + "attn_norm.weight", E, 1, F32),
            (p + "attn_q.weight", E, QW, Q8_0),
            (p + "attn_k.weight", E, KW, Q8_0),
            (p + "attn_v.weight", E, KW, Q8_0),
            (p + "attn_output.weight", QW, E, Q8_0),
            (p + "ffn_norm.weight", E, 1, F32),
            (p + "ffn_gate.weight", E, F, Q8_0),
            (p + "ffn_up.weight", E, F, Q8_0),
            (p + "ffn_down.weight", F, E, Q8_0),
        ]

    def nbytes(cols, rows, typ):
        return rows * cols * 4 if typ == F32 else q8_rows(cols, rows)

    alignment = 32
    # Assign each tensor's offset in the data section, aligned.
    offsets, cur = [], 0
    for (_n, cols, rows, typ) in tensors:
        offsets.append(cur)
        cur = (cur + nbytes(cols, rows, typ) + alignment - 1) // alignment * alignment

    # KVs and tensor infos are built separately so the header counts come from what
    # was actually written: a hand-maintained count silently shifted the tensor
    # section by one record and the loader reported "Invalid tensor descriptor".
    kv = Writer()
    w = kv
    w.kv_str("general.architecture", "llama")
    w.kv_str("general.name", f"synthetic-q8-{args.preset}")
    w.kv_u32("llama.embedding_length", E)
    w.kv_u32("llama.block_count", L)
    w.kv_u32("llama.attention.head_count", H)
    w.kv_u32("llama.attention.head_count_kv", KH)
    w.kv_u32("llama.feed_forward_length", F)
    w.kv_u32("llama.context_length", 2048)
    w.kv_u32("llama.rope.dimension_count", D)
    w.kv_f32("llama.rope.freq_base", cfg["rope_base"])
    w.kv_f32("llama.attention.layer_norm_rms_epsilon", 1e-5)
    w.kv_str("tokenizer.ggml.model", "llama")
    w.kv_str_array("tokenizer.ggml.tokens", [f"t{i}" for i in range(V)])
    w.kv_u32_array("tokenizer.ggml.token_type", [1] * V)
    kv_count = kv.kv_count

    info = Writer()
    w = info
    for (name, cols, rows, typ), off in zip(tensors, offsets):
        w.string(name)
        w.u32(2)
        w.u64(cols)
        w.u64(rows)
        w.u32(typ)
        w.u64(off)

    header = Writer()
    header.b += b"GGUF"
    header.u32(3)
    header.u64(len(tensors))
    header.u64(kv_count)
    w = Writer()
    w.b += header.b + kv.b + info.b

    pad = (-len(w.b)) % alignment
    w.b += b"\x00" * pad

    pattern = q8_pattern()
    f32_payload = struct.pack("<f", 1.0)
    with open(args.out, "wb") as f:
        f.write(w.b)
        for (name, cols, rows, typ) in tensors:
            if typ == F32:
                f.write(f32_payload * (rows * cols))
            else:
                blocks = rows * (cols // 32)
                f.write(pattern * blocks)
            end = f.tell() - len(w.b)
            next_off = (end + alignment - 1) // alignment * alignment
            f.write(b"\x00" * (next_off - end))
    total = sum(nbytes(c, r, t) for (_n, c, r, t) in tensors)
    print(f"wrote {args.out}: {L} layers, E={E}, H={H}, KH={KH}, D={D}, F={F}, "
          f"vocab={V}, tensors={len(tensors)}, ~{total/1e9:.2f} GB")


if __name__ == "__main__":
    main()
