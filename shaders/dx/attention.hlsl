// Causal multi-head / grouped-query attention over a device KV cache.
//
// One thread group owns one (token, head). The score tile is staged in shared
// memory in windows of 1024 keys and combined with a running softmax, so the
// kernel handles any context length without needing the whole score row resident
// and without atomics - two runs over the same inputs produce the same bits.
//
// The same shader serves decode (one token) and prefill (T tokens): prefill is
// just grid.y > 1 with each row attending to the causal prefix of its own
// position, which keeps one attention implementation to verify instead of two.
//
// P0: heads, kv_heads, head_dim, first_query_pos (absolute position of token 0)
// P1.x: first_pos (first cached key)   P1.y: inv_scale
// P1.z: context (keys per head)        P1.w: heads per kv head
#include "dx_common.hlsl"

#define TILE 1024u

groupshared float g_sc[TILE];
// Each reduction owns its partials and its broadcast cell. Sharing one array
// between them is a data race, not a style choice: cell 0 of that array holds the
// maximum while threads that have not read it back yet are still running, and the
// sum's first write to its own cell 0 can land before them. The trailing barrier
// of group_max orders the read for threads that have reached it; a thread that is
// still behind keeps racing, and nothing before the end-of-tile barrier stops it.
// The failure this produced on an Intel Xe iGPU (zen_d3d12_flash_parity, the two
// 128-token shapes) was exactly that shape: a few rows per dispatch came out
// scaled by exp(delta) - the sum's participants no longer shared one exp base - or
// with the upper half of head_dim wrong, a different set of rows on every run, and
// never once the KV cache or Q, which is why the inputs compared bit-identical.
groupshared float g_red_max[256];
groupshared float g_red_sum[256];

// Single-barrier reductions: thread 0 folds the 256 partials while the rest of
// the group waits on the final barrier. With one array each there is no read of a
// broadcast cell left unprotected - the next write to either array happens after
// the end-of-tile barrier in the kernel, which every thread reaches only after its
// own read. No extra barrier is needed.
float group_max(float v, uint tid)
{
    g_red_max[tid] = v;
    GroupMemoryBarrierWithGroupSync();
    if (tid == 0u)
    {
        float m = g_red_max[0];
        for (uint s = 1u; s < 256u; ++s) m = max(m, g_red_max[s]);
        g_red_max[0] = m;
    }
    GroupMemoryBarrierWithGroupSync();
    return g_red_max[0];
}

float group_sum(float v, uint tid)
{
    g_red_sum[tid] = v;
    GroupMemoryBarrierWithGroupSync();
    if (tid == 0u)
    {
        float sum = 0.0f;
        for (uint s = 0u; s < 256u; ++s) sum += g_red_sum[s];
        g_red_sum[0] = sum;
    }
    GroupMemoryBarrierWithGroupSync();
    return g_red_sum[0];
}

ByteAddressBuffer         qbuf   : register(t0);  // [tokens][heads][head_dim] fp32
ByteAddressBuffer         kcache : register(t1);  // [kv_heads][context][head_dim] fp32
ByteAddressBuffer         vcache : register(t2);
RWByteAddressBuffer       outbuf : register(u0);  // [tokens][heads][head_dim] fp32

[numthreads(256, 1, 1)]
void Attention(uint3 gid : SV_GroupID, uint3 tid3 : SV_GroupThreadID)
{
    const uint tid = tid3.x;
    const uint head      = gid.x;
    const uint token     = gid.y;
    const uint heads     = Pu(0, 0);
    const uint kv_heads  = Pu(0, 1);
    const uint head_dim  = Pu(0, 2);
    const uint q0        = Pu(0, 3);
    const uint first_pos = Pu(1, 0);
    const float inv_scale = Pf(1, 1);
    const uint context   = Pu(1, 2);
    const uint group     = max(Pu(1, 3), 1u);

    const uint kvh = head / group;
    const uint qpos = q0 + token;
    if (qpos < first_pos || head >= heads || kvh >= kv_heads || head_dim > 256u)
    {
        return;
    }
    const uint qbase = (token * heads + head) * head_dim;
    const uint kbase = (kvh * context) * head_dim;
    const uint obase = (token * heads + head) * head_dim;

    float acc = 0.0f;
    const bool owns_dim = tid < head_dim;
    float m_run = -3.0e38f;
    float l_run = 0.0f;

    for (uint tile_start = first_pos; tile_start <= qpos; tile_start += TILE)
    {
        const uint tile_n = min(TILE, qpos - tile_start + 1u);

        // Scores for this window: one thread covers every 256th key.
        float local_max = -3.0e38f;
        for (uint i = tid; i < tile_n; i += 256u)
        {
            const uint p = tile_start + i;
            const uint kp = kbase + p * head_dim;
            float dot = 0.0f;
            for (uint d = 0u; d < head_dim; ++d)
            {
                dot += qbuf.Load<float>(qbase * 4u + d * 4u) *
                       kcache.Load<float>(kp * 4u + d * 4u);
            }
            const float s = dot * inv_scale;
            g_sc[i] = s;
            local_max = max(local_max, s);
        }
        const float tile_max = group_max(local_max, tid);

        float local_sum = 0.0f;
        for (uint i = tid; i < tile_n; i += 256u)
        {
            local_sum += SafeExp(g_sc[i] - tile_max);
        }
        const float tile_sum = group_sum(local_sum, tid);

        const float new_max = max(m_run, tile_max);
        const float rescale = (m_run == -3.0e38f) ? 0.0f : SafeExp(m_run - new_max);
        acc *= rescale;
        l_run = l_run * rescale + tile_sum * SafeExp(tile_max - new_max);
        m_run = new_max;

        // Weighted values. Only the head_dim threads owning a dimension take
        // part; the others still reach the barrier at the top of the next round.
        if (owns_dim)
        {
            float part = 0.0f;
            for (uint i = 0; i < tile_n; ++i)
            {
                const uint p = tile_start + i;
                part += SafeExp(g_sc[i] - new_max) *
                        vcache.Load<float>(((kbase + p * head_dim) + tid) * 4u);
            }
            acc += part;
        }
        GroupMemoryBarrierWithGroupSync();
    }

    if (owns_dim)
    {
        outbuf.Store<float>(obase * 4u + tid * 4u, acc / max(l_run, 1.0e-20f));
    }
}
