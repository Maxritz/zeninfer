// Copies one token's K and V into the device KV cache.
//
// A pure layout move: no arithmetic, no barrier subtleties. Keeping it as a
// compute dispatch rather than two CopyBufferRegions means the destination
// addresses are computed once on the GPU (kv_head, context and head_dim are
// kernel arguments), so the host never has to build per-layer copy descriptors.
//
// P0: kv_heads, head_dim, context, position
#include "dx_common.hlsl"

ByteAddressBuffer   src_k : register(t0);  // [kv_heads][head_dim]
ByteAddressBuffer   src_v : register(t1);
RWByteAddressBuffer dst_k : register(u0);  // cache base for this layer
RWByteAddressBuffer dst_v : register(u1);

[numthreads(256, 1, 1)]
void KvStore(uint3 gid : SV_GroupID, uint3 tid : SV_GroupThreadID)
{
    const uint kv_heads = Pu(0, 0);
    const uint head_dim = Pu(0, 1);
    const uint context  = Pu(0, 2);
    const uint pos      = Pu(0, 3);
    const uint total = kv_heads * head_dim;

    for (uint i = gid.x * 256u + tid.x; i < total; i += 256u * 65535u)
    {
        const uint kvh = i / head_dim;
        const uint d = i % head_dim;
        const uint dst = ((kvh * context) + pos) * head_dim + d;
        dst_k.Store<float>(dst * 4u, src_k.Load<float>(i * 4u));
        dst_v.Store<float>(dst * 4u, src_v.Load<float>(i * 4u));
    }
}
