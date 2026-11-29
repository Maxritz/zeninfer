// ZenInfer D3D12 backend: keys-across-lanes prefill FlashAttention for head_dim 64.
//
// Why this kernel exists
// ----------------------
// flash_attention_keys.hlsl removes the per-key wave reduction by giving one lane a
// whole key row, but it needs head_dim exactly 128: 32 lanes x float4 is 128
// dimensions, both for the key row a lane reads and for the V slices the wave
// accumulates. At head_dim 64 that mapping leaves half of every wave idle - the dot is
// 16 float4 wide instead of 32 - so the 64-wide shapes stayed on the 8-token kernel with
// one WaveActiveSum per key.
//
// Here one 32-lane workgroup block carries TWO query heads: lanes 0-15 are one head,
// lanes 16-31 the next. A lane still owns a whole key row and finishes its 64-wide dot
// in registers (no cross-lane work for the score), while the V slices split the same way
// (16 lanes x float4 = 64 dimensions). Keys per tile drop to 16, one per lane of a half,
// so the wave stays full in both phases.
//
// The two halves are also the two heads of one GQA pair, and two blocks make up the four
// query heads of a KV head, so a single staged K tile serves all four heads - the same
// sharing the 128-wide kernel gets from its four waves. That keeps latency hiding in the
// staged reads: while one block is doing its reductions the other can be filling the
// tile, and the tile is only 16 x 17 float4 (4.3 KB) plus the 4 x 16 float4 Q rows.
//
// What is left across lanes is the tile's softmax statistics, one max and one sum per 16
// keys, each confined to a 16-lane half by explicit XOR masks below 16. P is broadcast
// with WaveReadLaneAt from the half that owns that key, so no P staging and no extra
// barrier.
//
// Numerics: same recurrence as flash_attention_keys.hlsl but with 16-key tiles instead of
// 32-key ones, so the max/rescale granularity differs in the last bits. The parity suite
// and the model's token ids are the checks.
//
// Measured on an RX 9070 XT, Llama-3.2-1B shape (32 heads, 8 kv heads, head_dim 64),
// 2048 query tokens, one layer, best of 12 (zen_d3d12_flash_parity --bench), against the
// 8-token kernel it displaces:
//
//   start_pos   flash_attention_tile.hlsl   this kernel
//   0            13.28 ms                    6.16 ms   (2.16x)
//   2048         34.62 ms                   13.24 ms   (2.61x)
//   4096         57.36 ms                   21.25 ms   (2.70x)
//   6144         80.07 ms                   29.64 ms   (2.70x)
//
// End to end on the same model (Q8_0, 2048-token prefill): 435.7 ms -> 301.8 ms,
// 4,700 -> 6,785 tok/s, with generated ids unchanged and equal to the CPU backend's.
//
// Host gate: head_dim == 64, heads / kv_heads == 4, and the same wave_tile_ok and
// ZEN_D3D12_FLASH_KEYS switches as the 128-wide kernel.

#define BLOCKS     2u                      // 32-lane blocks per workgroup
#define NTHREADS   (BLOCKS * 32u)
#define HPERBLK    2u                      // query heads per block (one per 16-lane half)
#define WAVES      (BLOCKS * HPERBLK)      // query heads per workgroup: one GQA group
#define FPH        16u                     // float4 per 64-wide head row
#define KT         16u                     // keys per tile: one per lane of a half
#define KROW       (KT + 1u)               // padded float4 row stride: odd, so no conflicts
#define FNEG       (-3.402823466e+38f)

cbuffer FlashAttnParams : register(b0)
{
    uint  tokens;          // query tokens in this prefill batch
    uint  heads;           // query heads
    uint  kv_heads;        // key/value heads (GQA)
    uint  head_dim;        // head dimension (always 64 here)
    float inv_scale;       // 1 / sqrt(head_dim)
    uint  kv_cache_base;   // element offset of this layer inside the KV cache
    uint  kv_cache_stride; // elements between consecutive tokens (kv_heads * head_dim)
    uint  valid_kv_tokens; // absolute count of populated KV positions
    uint  start_pos;       // absolute position of query token 0
    uint  first_pos;       // absolute first KV position to attend to
    uint  pad0;
    uint  pad1;
};

// Root descriptors carry no format, so viewing the float buffers as float4 is a pure
// addressing change. Every offset below is a multiple of four: head_dim is 64 and the
// KV cache stride is kv_heads * 64.
StructuredBuffer<float4> q4buf : register(t0);   // [tokens, heads, 16]
StructuredBuffer<float4> k4buf : register(t1);   // flat KV cache
StructuredBuffer<float4> v4buf : register(t2);
RWStructuredBuffer<float4> o4buf : register(u0); // [tokens, heads, 16]

groupshared float4 k_tile[KT][KROW];
groupshared float4 q_row[WAVES][FPH];

// Reductions confined to the 16 lanes that share a head. XOR masks below 16 never cross
// the half boundary, whatever the wave size: bit 4 (and bit 5 on a 64-lane wave) is
// untouched.
float half_max(float v) {
    const uint l = WaveGetLaneIndex();
    [unroll]
    for (uint m = 1u; m < 16u; m <<= 1u) {
        v = max(v, WaveReadLaneAt(v, l ^ m));
    }
    return v;
}

float half_sum(float v) {
    const uint l = WaveGetLaneIndex();
    [unroll]
    for (uint m = 1u; m < 16u; m <<= 1u) {
        v += WaveReadLaneAt(v, l ^ m);
    }
    return v;
}

[numthreads(NTHREADS, 1, 1)]
void FlashAttentionKeys64(uint3 gid : SV_GroupID, uint tid : SV_GroupThreadID)
{
    const uint half = tid & 15u;      // key index inside a tile, and V slice index
    const uint side = (tid >> 4u) & 1u; // which of the block's two heads
    const uint block = tid >> 5u;
    const uint h = gid.x * WAVES + block * HPERBLK + side;
    const uint token = gid.y;

    const uint gqa = max(1u, heads / kv_heads);
    const uint kv_head = h / gqa;
    const uint pos0 = start_pos + token;
    const uint row4 = (token * heads + h) * FPH;

    // Q row of this lane's head, staged once: 64 threads x 1 float4 covers all 4 heads.
    q_row[tid >> 4u][half] = q4buf[(token * heads + gid.x * WAVES + (tid >> 4u)) * FPH + half];

    const uint stride4 = kv_cache_stride >> 2;
    const uint base4 = (kv_cache_base >> 2) + kv_head * FPH;
    const uint j_end = min(pos0 + 1u, valid_kv_tokens);

    float m = FNEG;
    float l = 0.0f;
    float4 acc = float4(0.0f, 0.0f, 0.0f, 0.0f);

    // Tiles are aligned to KT so half k's key is always tbase + k.
    for (uint tbase = (first_pos / KT) * KT; tbase < j_end; tbase += KT) {
        // Stage the tile coalesced: each pass of NTHREADS covers a quarter of the
        // 16 x 16 rows x float4, 64 bytes per half-warp.
        [unroll]
        for (uint p = 0u; p < (KT * FPH) / NTHREADS; ++p) {
            const uint u = tid + p * NTHREADS;
            const uint row = u >> 4u;
            const uint c = u & 15u;
            const uint j = tbase + row;
            float4 kv = float4(0.0f, 0.0f, 0.0f, 0.0f);
            if (j < j_end) {
                kv = k4buf[base4 + j * stride4 + c];
            }
            k_tile[row][c] = kv;
        }
        GroupMemoryBarrierWithGroupSync();

        // This lane's key: the full 64-wide dot, no cross-lane work.
        float s0 = 0.0f;
        float s1 = 0.0f;
        float s2 = 0.0f;
        float s3 = 0.0f;
        [unroll]
        for (uint c = 0u; c < FPH; ++c) {
            const float4 qv = q_row[tid >> 4u][c];
            const float4 kv = k_tile[half][c];
            s0 += qv.x * kv.x;
            s1 += qv.y * kv.y;
            s2 += qv.z * kv.z;
            s3 += qv.w * kv.w;
        }
        float s = ((s0 + s1) + (s2 + s3)) * inv_scale;
        const uint jk = tbase + half;
        // j_end already bounds the causal end, so this covers the window start and the
        // mask at once.
        if (jk < first_pos || jk >= j_end) {
            s = FNEG;
        }

        const float smax = half_max(s);
        if (smax != FNEG) {
            const float mn = max(m, smax);
            const float corr = exp(m - mn);   // first tile: exp(-FLT_MAX) == 0
            const float p = exp(s - mn);      // masked lanes: exp(-FLT_MAX) == 0
            l = l * corr + half_sum(p);
            acc *= corr;
            // Broadcast each key's probability from the lane that owns it, inside this
            // head's 16-lane half; keys past the tile carry p == 0 so clamping the row
            // to the last valid key keeps the read in bounds without changing the sum.
            const uint anchor = WaveGetLaneIndex() & ~15u;
            [loop]
            for (uint jj = 0u; jj < KT; ++jj) {
                const float pj = WaveReadLaneAt(p, anchor + jj);
                const uint jr = min(tbase + jj, j_end - 1u);
                acc += pj * v4buf[base4 + jr * stride4 + half];
            }
            m = mn;
        }
        GroupMemoryBarrierWithGroupSync();
    }

    const float inv = (l > 0.0f) ? (1.0f / l) : 0.0f;
    o4buf[row4 + half] = acc * inv;
}
