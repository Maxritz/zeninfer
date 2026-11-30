// ZenInfer D3D12 backend: one-time int8 quantisation of the prefill activations for
// q8_0_gemm_i8 built with I8_PREQUANT=1 (q8_0_gemm_i8_pq.hlsl).
//
// Without this pass every row block of the i8 GEMM re-reads the fp32 activations and
// re-derives the per-(token, 32-column) int8 block and its scale, so the same 16.8 MB
// at T=512/8192 columns is streamed once per ffn-down row tile. This pass derives them
// once into 4.2 MB of int8 plus 512 KB of scales, and the GEMM then reads that.
//
// The arithmetic deliberately mirrors the GEMM's in-kernel path exactly - amax over the
// 32 columns of the block, inv = 127/amax, scale = amax/127, byte = round(clamp(v*inv,
// -127, 127)) with HLSL round() - so the consumer's dots and epilogue are bit-identical
// to the ones it computed inline. zen_d3d12_gemm_parity and the cross-build fingerprints
// gate that claim.
//
// One thread per (token, block): the thread owns all 32 columns, so no cross-thread or
// shuffle reduction is needed and the value order matches the GEMM's quad reduction
// (a max, exact under reordering).

cbuffer PrepParams : register(b0)
{
    uint blocks;   // columns / 32
    uint columns;  // columns per token
    uint tokens;   // rows of the activation matrix
};

ByteAddressBuffer   xraw : register(t2);  // [token][columns] float32, the GEMM's xraw
RWByteAddressBuffer qout : register(u0);  // [token][columns] int8
RWByteAddressBuffer ssc  : register(u1);  // [token][blocks] float32, bound at token*columns

[numthreads(256, 1, 1)]
void GemmQ8_0I8Prep(uint3 gid : SV_GroupID, uint tid : SV_GroupThreadID)
{
    const uint i = gid.x * 256u + tid;
    if (i >= tokens * blocks)
    {
        return;
    }

    const uint tok = i / blocks;
    const uint blk = i - tok * blocks;
    const uint xb = (tok * columns + blk * 32u) * 4u;

    float v[32];
    [unroll]
    for (uint j = 0; j < 8; ++j)
    {
        const float4 a = asfloat(xraw.Load<float4>(xb + j * 16u));
        v[j * 4u + 0u] = a.x;
        v[j * 4u + 1u] = a.y;
        v[j * 4u + 2u] = a.z;
        v[j * 4u + 3u] = a.w;
    }

    float amax = 0.0f;
    [unroll]
    for (uint j = 0; j < 32; ++j)
    {
        const float m = v[j] < 0.0f ? -v[j] : v[j];
        amax = m > amax ? m : amax;
    }

    // Same expressions as the GEMM: xsc[xt] = amax > 0 ? amax/127 : 0, inv = 127/amax.
    const float inv = amax > 0.0f ? 127.0f / amax : 0.0f;
    ssc.Store<float>((tok * blocks + blk) * 4u, amax > 0.0f ? amax / 127.0f : 0.0f);

    [unroll]
    for (uint g = 0; g < 8; ++g)
    {
        uint packed = 0u;
        [unroll]
        for (uint c = 0; c < 4; ++c)
        {
            const float q = min(max(v[g * 4u + c] * inv, -127.0f), 127.0f);
            packed |= ((uint)((int)round(q) & 0xFF)) << (c * 8u);
        }
        qout.Store<uint>(tok * columns + blk * 32u + g * 4u, packed);
    }
}
