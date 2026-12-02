// Q8_0 matrix-vector product, fp32 activations: the decode path.
//
// One 32-lane row per warp, 8 rows per 256-thread group. Lane l walks its row's
// blocks with stride 32, so a warp issues one contiguous 1 KB weight read and one
// contiguous 4 KB activation read per iteration - the widest access pattern the
// hardware can coalesce for this layout.
//
// Weights are the host's repacked layout: all 32-byte quant blocks for the tensor,
// row-major, followed by a separate fp32 scale plane. Keeping scales apart from
// quants makes every block load 16-byte aligned on every vendor.
#include "dx_common.hlsl"

ByteAddressBuffer         qbuf   : register(t0);  // 32 bytes per block, row-major
ByteAddressBuffer         sbuf   : register(t1);  // one fp32 scale per block
ByteAddressBuffer         xbuf   : register(t2);  // fp32 activations [columns]
RWByteAddressBuffer       yvec   : register(u0);  // fp32 rows

#define ROWS_PER_GROUP 8u

[numthreads(256, 1, 1)]
void MatVecQ8(uint3 gid : SV_GroupID, uint3 tid : SV_GroupThreadID)
{
    const uint lane = tid.x & 31u;
    const uint warp = tid.x >> 5u;
    const uint row  = gid.x * ROWS_PER_GROUP + warp;
    const uint rows = Pu(0, 0);
    const uint blocks_per_row = Pu(0, 1);

    float acc = 0.0f;
    if (row < rows && blocks_per_row > 0u)
    {
        const uint qbase = row * blocks_per_row * 32u;
        const uint sbase = row * blocks_per_row;
        for (uint b = lane; b < blocks_per_row; b += 32u)
        {
            const uint4 lo = qbuf.Load<uint4>(qbase + b * 32u);
            const uint4 hi = qbuf.Load<uint4>(qbase + b * 32u + 16u);
            const float scale = sbuf.Load<float>((sbase + b) * 4u);
            // Compensated add: the block dot is exact in fp32 for |q| <= 127 and
            // normal activations, and the running sum over hundreds of blocks is
            // where fp32 would otherwise drift past the 1e-5 parity gate.
            const float term = scale * BlockDotQ8(lo, hi, xbuf, b * 128u);
            const float t = acc + term;
            const float err = (abs(acc) > abs(term)) ? (acc - t) + term : (term - t) + acc;
            acc = t + err;
        }
    }

    float total = 0.0f;
    Reduce32(acc, lane, warp, total);
    if (lane == 0u && row < rows)
    {
        yvec.Store<float>(row * 4u, total);
    }
}
