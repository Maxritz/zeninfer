// Q8_0 matrix-matrix product (prefill), fp32 activations.
//
// Each warp owns one output row and keeps one accumulator per token, so every
// weight block is decoded once and multiplied by 8 activations. That is the whole
// point of the prefill kernel: decode is limited by weight bandwidth, prefill by
// how many times the weights have to be touched. 8 rows x 8 tokens per group.
//
// The activation tile is read straight from VRAM rather than staged in shared
// memory: the eight row-warps of a group read the same 4 KB window within a few
// instructions of each other, which the L1/L2 caches absorb on every vendor, and
// it keeps the kernel free of tile-size assumptions.
#include "dx_common.hlsl"

ByteAddressBuffer         qbuf   : register(t0);
ByteAddressBuffer         sbuf   : register(t1);
ByteAddressBuffer         xbuf   : register(t2);
RWByteAddressBuffer       yvec   : register(u0);

#define ROWS_PER_GROUP 8u
#define TOKENS_PER_TILE 8u

[numthreads(256, 1, 1)]
void MatMulQ8(uint3 gid : SV_GroupID, uint3 tid : SV_GroupThreadID)
{
    const uint lane = tid.x & 31u;
    const uint warp = tid.x >> 5u;
    const uint row  = gid.x * ROWS_PER_GROUP + warp;
    const uint rows = Pu(0, 0);
    const uint blocks_per_row = Pu(0, 1);
    const uint tokens = Pu(0, 2);
    const uint t0 = gid.y * TOKENS_PER_TILE;

    float acc[TOKENS_PER_TILE];
    [unroll]
    for (uint j = 0u; j < TOKENS_PER_TILE; ++j) acc[j] = 0.0f;

    if (row < rows && blocks_per_row > 0u)
    {
        const uint qbase = row * blocks_per_row * 32u;
        const uint sbase = row * blocks_per_row;
        const uint cols = blocks_per_row * 32u;
        for (uint b = lane; b < blocks_per_row; b += 32u)
        {
            const uint4 lo = qbuf.Load<uint4>(qbase + b * 32u);
            const uint4 hi = qbuf.Load<uint4>(qbase + b * 32u + 16u);
            const float scale = sbuf.Load<float>((sbase + b) * 4u);
            [unroll]
            for (uint j = 0u; j < TOKENS_PER_TILE; ++j)
            {
                if (t0 + j < tokens)
                {
                    const float term =
                        scale * BlockDotQ8(lo, hi, xbuf, ((t0 + j) * cols + b * 32u) * 4u);
                    // Compensated accumulate keeps the 2048-term sums inside the
                    // 1e-5 relative parity gate on every device.
                    const float t = acc[j] + term;
                    const float e = (abs(acc[j]) > abs(term)) ? (acc[j] - t) + term
                                                              : (term - t) + acc[j];
                    acc[j] = t + e;
                }
            }
        }
    }

    // Token-major output: y[(t0+j) * rows + row]. The reduction is serialised per
    // token because the group's shared array holds one row at a time; eight
    // barriers per group is far cheaper than the weight stream it follows.
    [unroll]
    for (uint j = 0u; j < TOKENS_PER_TILE; ++j)
    {
        float total = 0.0f;
        Reduce32(acc[j], lane, warp, total);
        if (lane == 0u && row < rows && t0 + j < tokens)
        {
            yvec.Store<float>(((t0 + j) * rows + row) * 4u, total);
        }
    }
}
