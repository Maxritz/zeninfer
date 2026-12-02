// K-quant and Q1_0 matrix product with fp32 activations.
//
// One 32-lane row per warp, 8 rows per group, four tokens per tile - the same
// shape as the Q8 kernels so the host schedules all weight formats identically.
// Decoding follows src/quant.cpp element by element; every branch is on the
// weight format, which is uniform for the whole dispatch.
//
// P0: rows, blocks_per_row, tokens, mode   (0 Q4_K, 1 Q5_K, 2 Q6_K, 3 Q1_0)
// Weights are the host's padded stream: 144/176 bytes are already 4-byte sized;
// Q6_K is padded 210 -> 216 and Q1_0 18 -> 24 so every block load is aligned.
#include "dx_common.hlsl"

ByteAddressBuffer         wbuf  : register(t0);
ByteAddressBuffer         xbuf  : register(t1);
RWByteAddressBuffer       yvec  : register(u0);

#define ROWS_PER_GROUP  8u
#define TOKENS_PER_TILE 4u

uint LoadByte(ByteAddressBuffer b, uint offset)
{
    return (b.Load(offset & ~3u) >> ((offset & 3u) * 8u)) & 255u;
}

int LoadI8(ByteAddressBuffer b, uint offset)
{
    const uint byte = LoadByte(b, offset);
    return int(byte) - ((byte & 128u) != 0u ? 256 : 0);
}

uint2 ScaleMinQ4K(ByteAddressBuffer b, uint base, uint j)
{
    if (j < 4u) return uint2(LoadByte(b, base + j) & 63u, LoadByte(b, base + j + 4u) & 63u);
    const uint s = LoadByte(b, base + j + 4u);
    return uint2((s & 15u) | ((LoadByte(b, base + j - 4u) >> 6u) << 4u),
                 (s >> 4u) | ((LoadByte(b, base + j) >> 6u) << 4u));
}

[numthreads(256, 1, 1)]
void MatMulKQuant(uint3 gid : SV_GroupID, uint3 tid : SV_GroupThreadID)
{
    const uint lane = tid.x & 31u;
    const uint warp = tid.x >> 5u;
    const uint row  = gid.x * ROWS_PER_GROUP + warp;
    const uint t0   = gid.y * TOKENS_PER_TILE;

    const uint rows        = Pu(0, 0);
    const uint blocks      = Pu(0, 1);
    const uint tokens      = Pu(0, 2);
    const uint mode        = Pu(0, 3);
    const uint block_bytes = (mode == 0u) ? 144u : (mode == 1u) ? 176u : (mode == 2u) ? 216u : 24u;
    const uint block_cols  = (mode == 3u) ? 128u : 256u;
    const uint cols        = blocks * block_cols;

    float acc[TOKENS_PER_TILE];
    [unroll]
    for (uint j = 0u; j < TOKENS_PER_TILE; ++j) acc[j] = 0.0f;

    if (row < rows && blocks > 0u)
    {
        for (uint b = 0u; b < blocks; ++b)
        {
            const uint base = (row * blocks + b) * block_bytes;

            if (mode == 3u)
            {
                // Q1_0: fp16 scale + 128 one-bit signs; lane owns elements
                // lane + k*32, which is bit lane of byte (e >> 3).
                const float d = HalfToFloat(wbuf.Load(base) & 65535u);
                [unroll]
                for (uint k = 0u; k < 4u; ++k)
                {
                    const uint e = lane + k * 32u;
                    const uint bit =
                        (LoadByte(wbuf, base + 2u + (e >> 3u)) >> (e & 7u)) & 1u;
                    const float w = (bit != 0u) ? d : -d;
                    const uint c = b * block_cols + e;
                    [unroll]
                    for (uint t = 0u; t < TOKENS_PER_TILE; ++t)
                        if (t0 + t < tokens)
                            acc[t] += w * xbuf.Load<float>(((t0 + t) * cols + c) * 4u);
                }
            }
            else if (mode == 2u)
            {
                // Q6_K: 128B ql, 64B qh, 16 signed group scales, fp16 d.
                const float d = HalfToFloat(wbuf.Load(base + 208u) & 65535u);
                [unroll]
                for (uint h = 0u; h < 2u; ++h)
                {
                    const uint ql = base + h * 64u;
                    const uint qh = base + 128u + h * 32u;
                    const uint sc = base + 192u + h * 8u;
                    const uint lo1 = LoadByte(wbuf, ql + lane);
                    const uint lo2 = LoadByte(wbuf, ql + 32u + lane);
                    const uint hi  = LoadByte(wbuf, qh + lane);
                    const uint is  = lane >> 4u;
                    const int q[4] = {
                        int((lo1 & 15u) | ((hi & 3u) << 4u)) - 32,
                        int((lo2 & 15u) | (((hi >> 2u) & 3u) << 4u)) - 32,
                        int((lo1 >> 4u) | (((hi >> 4u) & 3u) << 4u)) - 32,
                        int((lo2 >> 4u) | (((hi >> 6u) & 3u) << 4u)) - 32};
                    const float s[4] = {d * float(LoadI8(wbuf, sc + is)),
                                        d * float(LoadI8(wbuf, sc + is + 2u)),
                                        d * float(LoadI8(wbuf, sc + is + 4u)),
                                        d * float(LoadI8(wbuf, sc + is + 6u))};
                    const uint cbase = b * block_cols + h * 128u + lane;
                    [unroll]
                    for (uint k = 0u; k < 4u; ++k)
                    {
                        const float w = s[k] * float(q[k]);
                        const uint c = cbase + k * 32u;
                        [unroll]
                        for (uint t = 0u; t < TOKENS_PER_TILE; ++t)
                            if (t0 + t < tokens)
                                acc[t] += w * xbuf.Load<float>(((t0 + t) * cols + c) * 4u);
                    }
                }
            }
            else
            {
                // Q4_K / Q5_K: two fp16 scales, 12 packed scale/min bytes, then
                // the 4-bit quants (with a 5th high bit plane for Q5_K).
                const uint halves = wbuf.Load(base);
                const float d = HalfToFloat(halves & 65535u);
                const float dmin = HalfToFloat((halves >> 16u) & 65535u);
                const uint qbase = base + (mode == 1u ? 48u : 16u);
                [unroll]
                for (uint j = 0u; j < 8u; ++j)
                {
                    const uint2 sm = ScaleMinQ4K(wbuf, base + 4u, j);
                    const uint packed = LoadByte(wbuf, qbase + (j >> 1u) * 32u + lane);
                    uint q = (packed >> ((j & 1u) * 4u)) & 15u;
                    if (mode == 1u)
                        q |= ((LoadByte(wbuf, base + 16u + lane) >> j) & 1u) << 4u;
                    const float w = (d * float(sm.x)) * float(q) - dmin * float(sm.y);
                    const uint c = b * block_cols + j * 32u + lane;
                    [unroll]
                    for (uint t = 0u; t < TOKENS_PER_TILE; ++t)
                        if (t0 + t < tokens)
                            acc[t] += w * xbuf.Load<float>(((t0 + t) * cols + c) * 4u);
                }
            }
        }
    }

    [unroll]
    for (uint t = 0u; t < TOKENS_PER_TILE; ++t)
    {
        float total = 0.0f;
        Reduce32(acc[t], lane, warp, total);
        if (lane == 0u && row < rows && t0 + t < tokens)
        {
            yvec.Store<float>(((t0 + t) * rows + row) * 4u, total);
        }
    }
}
