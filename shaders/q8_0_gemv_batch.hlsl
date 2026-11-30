// ZenInfer D3D12 backend: batched Q8_0 GEMV prototype (B decode streams).
//
// PROTOTYPE, not a shipped path: reached only through gemv_q8_0_batched with
// ZEN_D3D12_GEMV_BATCH=1 set, and only from the bench tool. q8_0_gemv.hlsl stays the
// decode kernel and the reference this is checked against.
//
// Why it exists: single-stream decode streams the whole weight matrix per token
// (1.24 GB for Llama-3.2-1B Q8_0), so B independent streams pay that read B times.
// This kernel keeps the mapping of q8_0_gemv.hlsl - 256 threads, 8 rows per group, one
// warp per row, each lane owning every 32nd block of its row - and loads each 32-byte
// weight block ONCE, applying it to `batch` activation vectors held in the lane's
// accumulators. Weight traffic per step therefore stays at one pass for all B streams;
// per-token cost divides by B as long as the block read still dominates.
//
// Activation traffic is the price: each of the 8 warps in a group walks its own row, so
// the same B vectors are read 8 times per group. Those bytes come from cache (B*columns
// floats, 0.5 MB at B=16 and 8192 columns), and the weight stream is what the kernel is
// bound by, so no shared staging is done here. If measurements show the activation reads
// are not free, the fix is a shared-memory chunk stage, not a different mapping.
//
// Accumulation order per (row, block) is the same as q8_0_gemv.hlsl: lane strided over
// blocks, one scale multiplied onto each block's partial, then warp32_sum. A given (b,
// row) therefore sums in exactly the order the single-stream kernel sums it, so outputs
// are expected to match bit for bit - and the bench asserts that rather than assuming it.

cbuffer BatchGemvParams : register(b0)
{
    uint rows;
    uint blocks_per_row;
    uint rows_per_group;
    uint batch;          // 1..MAX_BATCH activation vectors in x/y
};

ByteAddressBuffer         qbuf : register(t0);   // 32 bytes per block
StructuredBuffer<float>   sbuf : register(t1);   // one fp32 scale per block
ByteAddressBuffer         xraw : register(t2);   // [b][columns] fp32
RWStructuredBuffer<float> yvec : register(u0);   // [b][rows] fp32

#define LANES      32u    // one warp per row, same as the single-stream kernel
#define MAX_BATCH  16u    // register budget: MAX_BATCH accumulators + partials

// Sum the 32 lanes that own one row; a bare WaveActiveSum would fold two rows together
// on wave64 (see q8_0_gemv.hlsl).
float warp32_sum(float v, uint lane)
{
    const uint base = WaveGetLaneIndex() - lane;
    [unroll]
    for (uint s = 16u; s > 0u; s >>= 1u) {
        const float other = WaveReadLaneAt(v, base + ((lane + s) & 31u));
        if (lane + s < 32u)
        {
            v += other;
        }
    }
    return v;
}

[numthreads(256, 1, 1)]
void GemvQ8_0B(uint3 gid : SV_GroupID, uint tid : SV_GroupThreadID)
{
    const uint local_row = tid / LANES;
    const uint lane      = tid % LANES;
    const uint row       = gid.x * rows_per_group + local_row;
    const uint cols      = blocks_per_row * 32u;

    float acc[MAX_BATCH];
    [unroll]
    for (uint i = 0; i < MAX_BATCH; ++i)
    {
        acc[i] = 0.0f;
    }

    if (row < rows)
    {
        const uint qbase = row * blocks_per_row * 32u;
        const uint sbase = row * blocks_per_row;

        for (uint b = lane; b < blocks_per_row; b += LANES)
        {
            const float scale = sbuf[sbase + b];
            const uint  xoff  = b * 32u;
            const uint  qoff  = qbase + b * 32u;

            // The one block read this kernel exists for: 32 bytes, once for all B.
            const uint4 v0 = qbuf.Load<uint4>(qoff);
            const uint4 v1 = qbuf.Load<uint4>(qoff + 16u);
            const uint w[8] = { v0.x, v0.y, v0.z, v0.w, v1.x, v1.y, v1.z, v1.w };

            float part[MAX_BATCH];
            [unroll]
            for (uint i = 0; i < MAX_BATCH; ++i)
            {
                part[i] = 0.0f;
            }

            [unroll]
            for (uint k = 0; k < 8u; ++k)
            {
                const uint ww = w[k];
                // Dequantise the four bytes once; every stream reuses them.
                const float q0 = (float)(ww & 0xFFu) - 256.0f * (float)((ww >> 7u) & 1u);
                const float q1 = (float)((ww >> 8u) & 0xFFu) - 256.0f * (float)(((ww >> 8u) >> 7u) & 1u);
                const float q2 = (float)((ww >> 16u) & 0xFFu) - 256.0f * (float)(((ww >> 16u) >> 7u) & 1u);
                const float q3 = (float)((ww >> 24u) & 0xFFu) - 256.0f * (float)(((ww >> 24u) >> 7u) & 1u);
                const uint  xo = xoff + k * 4u;

                [unroll]
                for (uint bi = 0; bi < MAX_BATCH; ++bi)
                {
                    // `batch` is uniform across the warp, so an unused stream's body is
                    // skipped rather than predicated per lane.
                    if (bi < batch)
                    {
                        const float4 xv =
                            asfloat(xraw.Load<float4>((bi * cols + xo) * 4u));
                        part[bi] += q0 * xv.x + q1 * xv.y + q2 * xv.z + q3 * xv.w;
                    }
                }
            }

            [unroll]
            for (uint bi = 0; bi < MAX_BATCH; ++bi)
            {
                if (bi < batch)
                {
                    acc[bi] += scale * part[bi];
                }
            }
        }
    }

    [unroll]
    for (uint bi = 0; bi < MAX_BATCH; ++bi)
    {
        if (bi < batch)
        {
            const float total = warp32_sum(acc[bi], lane);
            if (lane == 0u && row < rows)
            {
                yvec[bi * rows + row] = total;
            }
        }
    }
}
