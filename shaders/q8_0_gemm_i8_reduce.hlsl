// Sums the split-K partial tiles of q8_0_gemm_i8 into the fp32 output row.
//
//   partials[u1]  [split][token][row] floats
//   yvec[u0]      [token][row] floats
//
// Deterministic: the partials are added in split order, so a given dispatch always
// produces the same bits. The split count arrives in the tokens_per_tile slot of
// GemmParams, which the i8 kernel does not read.
cbuffer GemmParams : register(b0)
{
    uint rows;
    uint blocks_per_row;
    uint token_count;
    uint splits;
};

RWByteAddressBuffer       partials : register(u1);
RWStructuredBuffer<float> yvec     : register(u0);

[numthreads(256, 1, 1)]
void GemmQ8_0I8Reduce(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID)
{
    const uint elements = token_count * rows;
    const uint i = gid.x * 256u + gtid.x;
    if (i >= elements)
    {
        return;
    }
    float acc = 0.0f;
    for (uint s = 0; s < splits; ++s)
    {
        acc += partials.Load<float>((s * elements + i) * 4u);
    }
    yvec[i] = acc;
}
