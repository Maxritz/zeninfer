// Rotary position embedding, one thread per head element.
//
// The cos/sin tables are computed on the host on purpose: recomputing them with
// powf/cosf in the shader would differ in the last bits from the double-promoted
// reference and could flip a sampled token id. The shader only rotates.
//
// Every output element is written, including the ones outside the rotated range
// (a partial-rotary model has head_dim > 2 * pairs). Iterating pairs and
// copying the complement would leave gaps as soon as pairs < head_dim / 2, so
// each thread decides for its own element whether it rotates or passes through.
//
// P0: tokens, heads, head_dim, pairs
// P1.x: interleaved (0 = NeoX half-split, 1 = adjacent pairs)  P1.y: cos stride
#include "dx_common.hlsl"

ByteAddressBuffer   xin    : register(t0);
ByteAddressBuffer   cos_t  : register(t1);
ByteAddressBuffer   sin_t  : register(t2);
RWByteAddressBuffer xout   : register(u0);

[numthreads(256, 1, 1)]
void Rope(uint3 gid : SV_GroupID, uint3 tid : SV_GroupThreadID)
{
    const uint tokens = Pu(0, 0);
    const uint heads = Pu(0, 1);
    const uint head_dim = Pu(0, 2);
    const uint pairs = Pu(0, 3);
    const uint interleaved = Pu(1, 0);
    const uint cos_stride = Pu(1, 1);

    const uint total = tokens * heads * head_dim;
    for (uint idx = gid.x * 256u + tid.x; idx < total; idx += 256u * 65535u)
    {
        const uint i = idx % head_dim;
        const uint rest = idx / head_dim;
        const uint head = rest % heads;
        const uint token = rest / heads;
        const uint base = (token * heads + head) * head_dim;

        float v = xin.Load<float>((base + i) * 4u);

        if (interleaved != 0u)
        {
            // Adjacent pairs: element 2k is the "a" of pair k, 2k+1 the "b".
            // Both partners are addressed from the even index; computing the odd
            // element's partner as i - 1 underflows to a 4 GB offset when i == 0,
            // and the driver hoists that load out of the branch (observed as a
            // hung dispatch).
            const uint slot = i >> 1u;
            if (slot < pairs)
            {
                const uint t = (token * cos_stride + slot) * 4u;
                const float c = cos_t.Load<float>(t);
                const float s = sin_t.Load<float>(t);
                const uint even = slot * 2u;
                const float a = xin.Load<float>((base + even) * 4u);
                const float b = xin.Load<float>((base + even + 1u) * 4u);
                v = ((i & 1u) == 0u) ? (a * c - b * s) : (a * s + b * c);
            }
        }
        else if (i < pairs)
        {
            // NeoX half-split: the rotated span is 2 * pairs wide and its two
            // halves are `pairs` apart, so a partial-rotary head leaves the tail
            // past 2 * pairs untouched.
            const uint t = (token * cos_stride + i) * 4u;
            const float c = cos_t.Load<float>(t);
            const float s = sin_t.Load<float>(t);
            const float b = xin.Load<float>((base + i + pairs) * 4u);
            v = v * c - b * s;
        }
        else if (i < 2u * pairs)
        {
            const uint slot = i - pairs;
            const uint t = (token * cos_stride + slot) * 4u;
            const float c = cos_t.Load<float>(t);
            const float s = sin_t.Load<float>(t);
            const float a = xin.Load<float>((base + slot) * 4u);
            v = a * s + v * c;
        }

        xout.Store<float>((base + i) * 4u, v);
    }
}
