// Shared conventions for the ZenInfer compute shaders.
//
// Every shader takes the same 16 root constants (four uint4s) and at most four
// root SRVs (t0..t3) and four root UAVs (u0..u3). There are no descriptor heaps:
// the host binds virtual addresses directly, which keeps the per-dispatch CPU
// cost a handful of root writes on every vendor.
//
// Reductions never assume a wave width. Intel Xe executes these shaders with
// waves of 8, 16 or 32 lanes depending on the dispatch; AMD uses 32 or 64. A
// group-wide shared-memory reduction is therefore the only portable way to sum
// a row, so that is what every kernel here uses.

cbuffer Params : register(b0)
{
    uint4 P[4];
};

uint  Pu(uint i, uint c) { return P[i][c]; }
float Pf(uint i, uint c) { return asfloat(P[i][c]); }

// Sign-extends byte b of a packed uint.
int SignedByte(uint packed, uint byte_index)
{
    return int(packed << (24u - 8u * byte_index)) >> 24;
}

// One Q8_0 block: 32 signed bytes packed into two uint4s, multiplied by 32 fp32
// activations loaded from a ByteAddressBuffer. The block's scale is applied by
// the caller because scaled blocks accumulate differently per kernel.
float BlockDotQ8(uint4 lo, uint4 hi, ByteAddressBuffer xbuf, uint xbyte_offset)
{
    uint p[8] = {lo.x, lo.y, lo.z, lo.w, hi.x, hi.y, hi.z, hi.w};
    float acc = 0.0f;
    [unroll]
    for (uint w = 0u; w < 8u; ++w)
    {
        [unroll]
        for (uint k = 0u; k < 4u; ++k)
        {
            const int q = SignedByte(p[w], k);
            const float xv = xbuf.Load<float>(xbyte_offset + (w * 4u + k) * 4u);
            acc += float(q) * xv;
        }
    }
    return acc;
}

// Portable reduction of one value per lane across a 32-lane row. `slot` is the
// row's slot in the group's shared array, `lane` the thread's position inside it.
// The array is file-scope so it can be passed by name to every kernel; HLSL does
// not carry array references across function boundaries.
groupshared float g_red[8][32];

void Reduce32(float value, uint lane, uint slot, out float total)
{
    g_red[slot][lane] = value;
    GroupMemoryBarrierWithGroupSync();
    total = 0.0f;
    if (lane == 0u)
    {
        float sum = 0.0f;
        [unroll]
        for (uint i = 0u; i < 32u; ++i) sum += g_red[slot][i];
        total = sum;
    }
}

// Exp with a cheap clamp so a degenerate row cannot produce NaNs.
float SafeExp(float x) { return exp(clamp(x, -80.0f, 40.0f)); }

// IEEE-754 binary16 -> binary32, bit for bit identical to the host's
// half_to_float. The hardware conversion is avoided on purpose: some drivers
// flush half-precision subnormals to zero, which changes a quantized block's
// scale (quantizers do emit subnormal scales) and silently shifts the result.
float HalfToFloat(uint h)
{
    const uint sign = (h & 0x8000u) << 16u;
    const uint exp = (h >> 10u) & 31u;
    uint mant = h & 1023u;
    uint bits;
    if (exp == 0u)
    {
        if (mant == 0u)
        {
            bits = sign;
        }
        else
        {
            int e = -14;
            while ((mant & 1024u) == 0u)
            {
                mant <<= 1u;
                --e;
            }
            mant &= 1023u;
            bits = sign | (uint(e + 127) << 23u) | (mant << 13u);
        }
    }
    else if (exp == 31u)
    {
        bits = sign | 0x7f800000u | (mant << 13u);
    }
    else
    {
        bits = sign | ((exp + 112u) << 23u) | (mant << 13u);
    }
    return asfloat(bits);
}

