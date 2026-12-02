// Element-wise kernels: RMS norm, SiLU(gate)*up, residual add.
//
// All three share the flat 256-thread grid. RMS norm is one group per row so its
// mean-of-squares reduction never crosses a row boundary; the two point-wise
// kernels use a grid-stride loop over the whole vector.
#include "dx_common.hlsl"

ByteAddressBuffer   in_a   : register(t0);
ByteAddressBuffer   in_b   : register(t1);
ByteAddressBuffer   weight : register(t2);
RWByteAddressBuffer out_v  : register(u0);

groupshared float g_ss[256];

// Grid-stride width: the host caps the x dimension at 65535 groups, so this
// stride guarantees every element is visited exactly once whatever the launch.
#define FLAT_STRIDE (256u * 65535u)

// --- out[r][c] = x[r][c] * rsqrt(mean(x^2) + eps) * w[c] ---------------------
// P0: rows, cols   P1.x: epsilon
[numthreads(256, 1, 1)]
void RmsNorm(uint3 gid : SV_GroupID, uint3 tid : SV_GroupThreadID)
{
    const uint row = gid.x;
    const uint cols = Pu(0, 1);
    const float eps = Pf(1, 0);
    const uint base = row * cols;

    float ss = 0.0f;
    for (uint i = tid.x; i < cols; i += 256u)
    {
        const float v = in_a.Load<float>((base + i) * 4u);
        ss += v * v;
    }
    g_ss[tid.x] = ss;
    GroupMemoryBarrierWithGroupSync();
    // One barrier, then the first thread folds the 256 partials. A tree across
    // barriers is faster on paper; this keeps the reduction obviously correct on
    // every driver and the cost is 255 adds per row.
    if (tid.x == 0u)
    {
        float sum = 0.0f;
        for (uint s = 0u; s < 256u; ++s) sum += g_ss[s];
        g_ss[0] = sum;
    }
    GroupMemoryBarrierWithGroupSync();

    const float inv = rsqrt(g_ss[0] / float(cols) + eps);
    for (uint i = tid.x; i < cols; i += 256u)
    {
        out_v.Store<float>((base + i) * 4u,
                           in_a.Load<float>((base + i) * 4u) * inv *
                               in_b.Load<float>(i * 4u));
    }
}

// --- out[i] = (a[i] / (1 + exp(-a[i]))) * b[i] ------------------------------
// P0: count
[numthreads(256, 1, 1)]
void SiluMul(uint3 gid : SV_GroupID, uint3 tid : SV_GroupThreadID)
{
    const uint count = Pu(0, 0);
    for (uint i = gid.x * 256u + tid.x; i < count; i += FLAT_STRIDE)
    {
        const float a = in_a.Load<float>(i * 4u);
        out_v.Store<float>(i * 4u, (a / (1.0f + exp(-a))) * in_b.Load<float>(i * 4u));
    }
}

// --- out[i] = a[i] + b[i] ---------------------------------------------------
// P0: count
[numthreads(256, 1, 1)]
void AddN(uint3 gid : SV_GroupID, uint3 tid : SV_GroupThreadID)
{
    const uint count = Pu(0, 0);
    for (uint i = gid.x * 256u + tid.x; i < count; i += FLAT_STRIDE)
    {
        out_v.Store<float>(i * 4u, in_a.Load<float>(i * 4u) + in_b.Load<float>(i * 4u));
    }
}

// --- in place: x *= scalar --------------------------------------------------
// P0: count  P1.x: scalar
[numthreads(256, 1, 1)]
void Scale(uint3 gid : SV_GroupID, uint3 tid : SV_GroupThreadID)
{
    const uint count = Pu(0, 0);
    const float s = Pf(1, 0);
    for (uint i = gid.x * 256u + tid.x; i < count; i += FLAT_STRIDE)
    {
        out_v.Store<float>(i * 4u, in_a.Load<float>(i * 4u) * s);
    }
}
