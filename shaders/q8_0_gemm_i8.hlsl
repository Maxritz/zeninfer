// ZenInfer D3D12 backend: Q8_0 batched matrix product, integer domain (prefill).
//
// No dequantisation of weights. The raw Q8_0 bytes are copied into shared memory as
// they are; activations are converted to int8 once per 32-element block; every
// multiply-accumulate runs in dot4add_i8packed. The only float arithmetic left is the
// block epilogue: one scale pair per output element per block, i.e. 32 float
// multiply-adds per 1024 integer multiply-accumulates.
//
// Measured chain that led here, zen_d3d12_gemm_bench, one layer's four matmuls:
//   q8_0_gemm_t.hlsl      fp32, dequant in the inner loop, scalar shared reads   4.42 TFLOP/s
//   q8_0_gemm_dp4a.hlsl   dp4a, one warp per row, host-quantised activations     0.98 TFLOP/s
//   this kernel, 64x64 tile, 4x4 accumulators, K step = 32 columns               5.37 TFLOP/s
//   this kernel, 64x64 tile, 4x4 accumulators, K step = 128 columns              4.54 TFLOP/s
// The 128-column K step amortised three barriers over four times the work and came
// out *slower*: it needed 23.5 KB of shared memory per workgroup, which cost about
// four times the residency. So this kernel is latency-bound, not barrier-bound, and
// the lever is work per thread at a small footprint - hence an 8-row x 4-token micro
// tile on a 128-row x 128-token workgroup tile: two micro-tiles per thread, so a B
// block staged once serves both 64-token subtiles instead of being restreamed by a
// second workgroup.
//
// That conclusion was measured again with the dispatch repeated inside one submission
// (gemm bench, reps=20, which removes the host copy that used to dominate a single
// call). Per 32-column block, at the 128-row x 64-token workgroup this tile widened
// from (the numbers are what motivated the widening, not a measurement of it):
//   full block                                   0.24 ms   (ffn_gate, 17.8 TFLOP/s)
//   same block, weights+activations not loaded   0.12 ms   (35.9 TFLOP/s)
//   same block, one quarter of the dot products  0.19 ms   (22.6 TFLOP/s)
// So 57% of the inner loop is waiting on the weight/activation loads and only ~36% is
// dot4add issue. Three changes follow from that, and they are what this version does:
//
//   1. The next block's weight uint4 (16 B per lane, two lanes per 32-byte block) is
//      fetched *before* the current block's dots, so its latency overlaps a full
//      block of arithmetic instead of stalling in front of the barrier.
//   2. The activation floats are loaded once into registers and quantised from those
//      registers. The old version loaded the same 32 floats twice: once for the
//      per-thread |x| maximum, once to quantise.
//   3. The four threads that share a token reduce their partial |x| maxima with a
//      four-lane shuffle instead of through a groupshared array, which removes the
//      barrier that array needed. Two barriers per block remain, the minimum that
//      keeps the double-buffered stage and the dots from overlapping.
//
// Plain Direct3D 12: [numthreads(16,16)], no lane-count assumptions. The shuffle uses
// xor-within-quad (lane ^ 1, lane ^ 2), which stays inside the four consecutive lanes
// that stage one token on both wave32 and wave64, so no wave size is assumed. Shader
// Model 6.4 is required for dot4add_i8packed; a device below that fails to build the
// PSO and the caller keeps the fp32 tile.
//
// Accuracy: unchanged from the previous version. Activations are int8 with one scale
// per 32-element block (max|x|/127), the same granularity the weight blocks already
// use, so the error is bounded by the int8 activation step rather than by the
// reduction. Not bit-parity with the fp32 path; zen_d3d12_gemm_parity gates it.
//
// Measurement switches (all default 0, only read by dxc -D so a compiled-out probe
// costs nothing):
//   I8_ABLATE_NO_GLOBAL=1   lane-varying values instead of the weight/activation loads
//   I8_ABLATE_NO_XLOAD=1    lane-varying values instead of the activation loads only
//   I8_ABLATE_NO_LDS=1      lane-varying values instead of the shared-memory reads
//   I8_ABLATE_FEWER_DOTS=1  one dot per four (wrong results on purpose)
//   I8_ABLATE_NO_EPILOGUE=1 accumulate the raw dot, no per-block scale pair
// Each is a probe, never shipped. The mid-file redefinitions used to silently
// override the command line (the compiler warned "macro redefined" and the probe
// measured nothing); they are guarded with #if !defined now.

#if !defined(I8_ABLATE_NO_LDS)
#define I8_ABLATE_NO_LDS 0
#endif
#if !defined(I8_ABLATE_FEWER_DOTS)
#define I8_ABLATE_FEWER_DOTS 0
#endif
#if !defined(I8_ABLATE_NO_GLOBAL)
#define I8_ABLATE_NO_GLOBAL 0
#endif
#if !defined(I8_ABLATE_NO_XLOAD)
#define I8_ABLATE_NO_XLOAD 0
#endif
#if !defined(I8_ABLATE_NO_EPILOGUE)
#define I8_ABLATE_NO_EPILOGUE 0
#endif
// K splits per row tile: 1 (default) is the single-pass kernel. The split build is a
// separate PSO (q8_0_gemm_i8_split.hlsl) and writes one partial tile per split, which
// q8_0_gemm_i8_reduce sums in split order.
#if !defined(I8_KSPLITS)
#define I8_KSPLITS 1
#endif

// I8_PREQUANT=1: the activations arrive already quantised - int8 blocks plus one fp32
// scale per (token, 32-column block) - written once by q8_0_gemm_i8_prep.hlsl, instead of
// fp32 that every row block re-loads and re-quantises. The prep pass mirrors this kernel's
// arithmetic exactly, so the bits are unchanged while the activation stream a workgroup
// reads drops from 4 bytes to 1 per element (16.8 MB -> 4.2 MB at T=512 for ffn-down).
// Built as its own PSO: q8_0_gemm_i8_pq.hlsl.
#if !defined(I8_PREQUANT)
#define I8_PREQUANT 0
#endif

cbuffer GemmParams : register(b0)
{
    uint rows;
    uint blocks_per_row;
    uint token_count;
    uint tokens_per_tile;
};

ByteAddressBuffer         qbuf   : register(t0);  // 32 raw bytes per Q8_0 block
StructuredBuffer<float>   sbuf   : register(t1);  // one fp32 scale per weight block
ByteAddressBuffer         xraw   : register(t2);  // [token][columns] float32
#if I8_PREQUANT
// [token][columns] int8, then one fp32 scale per (token, 32-column block) starting at
// token_count * columns: the layout q8_0_gemm_i8_prep.hlsl writes. Bound as the u1 root
// UAV so the prep dispatch's writes need no state transition, only a UAV barrier.
RWByteAddressBuffer       xprep  : register(u1);
#endif
RWStructuredBuffer<float> yvec   : register(u0);  // [token][rows]

#define TS 64u                     // tokens per subtile
#define TM (2u * TS)               // tokens per workgroup tile: two subtiles share each staged block
#define RM 128u                    // rows per workgroup tile
#define KC 32u                     // columns per K step: exactly one Q8_0 block
#define KG (KC / 4u)               // 8 four-byte groups: one dp4a each
#define WSTRIDE (RM + 4u)          // 132 uints per group row
#define XSTRIDE (TM + 4u)          // 132 uints per group row

groupshared uint  ws[KG][WSTRIDE];   // raw weight groups [group][row]
groupshared uint  xs[KG][XSTRIDE];   // int8 activation groups [group][token]
groupshared float wsc[RM];           // weight block scale per row
groupshared float xsc[TM];           // activation block scale per token

[numthreads(16, 16, 1)]
void GemmQ8_0I8(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID)
{
    // SV_GroupThreadID is uint3. Declaring it as a scalar uint silently binds only .x,
    // so in a 2-D group every thread would read tid 0..15, ty would always be zero and
    // three quarters of the tile would never be written - which is exactly how this
    // kernel first failed: rows 8..127 came back zero and the uninitialised half of
    // the scale table came back as Inf. Flatten it explicitly.
    const uint tid = gtid.x + gtid.y * 16u;
    const uint tx = tid & 15u;              // token group: four tokens
    const uint ty = tid >> 4u;              // row group: eight rows
    const uint t_base = tx * 4u;
    const uint r_base = ty * 8u;

    const uint row0 = gid.x * RM;
    const uint tok0 = gid.y * TM;
    const uint cols = blocks_per_row * 32u;
    // Split-K: group z owns blocks [k_begin, k_end) of the row. With I8_KSPLITS == 1
    // that is the whole row for the single group, so the plain kernel keeps its
    // original loop bounds. The COUNT comes from the host (tokens_per_tile, which this
    // kernel otherwise never reads) rather than from the compile-time constant: baking
    // 4 into the CSO while dispatching z = 2 left half of K unsummed, which is a silent
    // wrong answer, not a slow one.
    const uint ksplits = I8_KSPLITS > 1u ? max(tokens_per_tile, 1u) : 1u;
    const uint k_begin = (blocks_per_row * gid.z) / ksplits;
    const uint k_end = (blocks_per_row * (gid.z + 1u)) / ksplits;

    // Weights: thread t stages row (t >> 1), 16 bytes of it - two threads cover one
    // 32-byte block, so the load is a 16-byte vector and consecutive threads read
    // consecutive 16-byte slices.
    const uint w_srow = tid >> 1u;          // 0..127
    const uint w_soff = (tid & 1u) * 16u;   // 0 or 16 bytes
    const uint w_g0 = w_soff >> 2u;         // group 0 or 4
    // Activations: thread t stages token (t >> 2), 8 columns of it - four threads
    // cover one 32-float row, and those four threads are consecutive, so they are one
    // quad for the shuffle reduction below.
    const uint x_stok = tid >> 2u;          // 0..63
    const uint x_scol = (tid & 3u) * 8u;    // 0, 8, 16, 24
    const uint x_g0 = x_scol >> 2u;         // 0, 2, 4, 6

    const uint w_row = row0 + w_srow;
    const bool w_ok = w_row < rows;
    // Activation token of subtile 0; subtile 1 is TS tokens further on. Both stages
    // index by subtile so each is one unrolled body instead of two copies.
    const uint x_tok0 = tok0 + x_stok;
    const uint w_base_va = (w_row * blocks_per_row) * 32u + w_soff;
    const uint s_base = w_row * blocks_per_row;

    // Two 4-token micro-tiles per thread, one per 64-token subtile: the B block
    // staged once per K step feeds both, which is the whole point of the wider tile.
    float acc[2][8][4];
    [unroll]
    for (uint s = 0; s < 2; ++s)
    {
        [unroll]
        for (uint i = 0; i < 8; ++i)
        {
            [unroll]
            for (uint j = 0; j < 4; ++j)
            {
                acc[s][i][j] = 0.0f;
            }
        }
    }

    // ---- prologue: block 0's weights into registers, so the loop body can prefetch
    // block b + 1 while it works on block b.
    uint4 wp = uint4(0u, 0u, 0u, 0u);
    float wscale = 0.0f;
#if I8_ABLATE_NO_GLOBAL
    wp = uint4(0x01010101u * (tid + 1u), 0x02020202u ^ tid, 0x03030303u + tid, 0x04040404u * tid);
    wscale = 0.5f;
#else
    if (w_ok)
    {
        wp = qbuf.Load<uint4>(w_base_va + k_begin * 32u);
        wscale = sbuf[s_base + k_begin];
    }
#endif

    // Prequant only: the fp32 activations are a quarter of the buffer away from the
    // scales in the same allocation, so one binding covers both.
    const uint xact_bytes = token_count * cols;

    for (uint b = k_begin; b < k_end; ++b)
    {
        // ---- activations: one global read of this block's 32 floats per subtile,
        // kept in registers for both the maximum and the quantisation.
#if !I8_PREQUANT
        float xv[2][8];
        [unroll]
        for (uint s = 0; s < 2; ++s)
        {
            [unroll]
            for (uint j = 0; j < 8; ++j)
            {
                xv[s][j] = 0.0f;
            }
            const uint tok = x_tok0 + s * TS;
            if (tok >= token_count)
            {
                continue;
            }
#if I8_ABLATE_NO_GLOBAL || I8_ABLATE_NO_XLOAD
            xv[s][0] = 0.25f + b; xv[s][1] = 0.5f;  xv[s][2] = 0.75f;     xv[s][3] = 1.0f;
            xv[s][4] = 1.25f;     xv[s][5] = 1.5f;  xv[s][6] = 1.75f;     xv[s][7] = 2.0f + tid + s;
#else
            const uint xb = (tok * cols + b * 32u + x_scol) * 4u;
            const float4 a = asfloat(xraw.Load<float4>(xb));
            const float4 c = asfloat(xraw.Load<float4>(xb + 16u));
            xv[s][0] = a.x; xv[s][1] = a.y; xv[s][2] = a.z; xv[s][3] = a.w;
            xv[s][4] = c.x; xv[s][5] = c.y; xv[s][6] = c.z; xv[s][7] = c.w;
#endif
        }

        // ---- block maximum over the four threads that share this token: xor within
        // the quad, which is the same four consecutive lanes on wave32 and wave64.
        const uint lane = WaveGetLaneIndex();
        float amax[2];
        float inv[2];
        [unroll]
        for (uint s = 0; s < 2; ++s)
        {
            float m0 = 0.0f;
            [unroll]
            for (uint j = 0; j < 8; ++j)
            {
                const float m = xv[s][j] < 0.0f ? -xv[s][j] : xv[s][j];
                m0 = m > m0 ? m : m0;
            }
            m0 = max(m0, WaveReadLaneAt(m0, lane ^ 1u));
            amax[s] = max(m0, WaveReadLaneAt(m0, lane ^ 2u));
            inv[s] = amax[s] > 0.0f ? 127.0f / amax[s] : 0.0f;
        }
#endif

        // ---- prefetch block b + 1 before anything blocks on the current block.
        uint4 wp_next = wp;
        float wscale_next = wscale;
#if !I8_ABLATE_NO_GLOBAL
        if (b + 1u < k_end && w_ok)
        {
            wp_next = qbuf.Load<uint4>(w_base_va + (b + 1u) * 32u);
            wscale_next = sbuf[s_base + b + 1u];
        }
#endif

        // ---- stage the current block. Safe to write here: the barrier at the end of
        // the previous iteration means every thread has finished reading the stage.
        ws[w_g0 + 0u][w_srow] = wp.x;
        ws[w_g0 + 1u][w_srow] = wp.y;
        ws[w_g0 + 2u][w_srow] = wp.z;
        ws[w_g0 + 3u][w_srow] = wp.w;
        wsc[w_srow] = wscale;

        [unroll]
        for (uint s = 0; s < 2; ++s)
        {
            const uint xt = x_stok + s * TS;
            const uint tok = x_tok0 + s * TS;
#if I8_PREQUANT
            // Already quantised by the prep pass: 8 bytes of int8 and the block scale.
            uint xq0 = 0u;
            uint xq1 = 0u;
            float xs_here = 0.0f;
            if (tok < token_count)
            {
                const uint qb = tok * cols + b * 32u + x_scol;
                xq0 = xprep.Load<uint>(qb);
                xq1 = xprep.Load<uint>(qb + 4u);
                xs_here = asfloat(xprep.Load<uint>(xact_bytes +
                                                   (tok * blocks_per_row + b) * 4u));
            }
            xsc[xt] = xs_here;
            xs[x_g0 + 0u][xt] = xq0;
            xs[x_g0 + 1u][xt] = xq1;
#else
            xsc[xt] = amax[s] > 0.0f ? amax[s] / 127.0f : 0.0f;
            uint xq0 = 0u;
            uint xq1 = 0u;
            [unroll]
            for (uint j = 0; j < 4; ++j)
            {
                const float v0 = min(max(xv[s][j] * inv[s], -127.0f), 127.0f);
                const float v1 = min(max(xv[s][j + 4u] * inv[s], -127.0f), 127.0f);
                xq0 |= ((uint)((int)round(v0) & 0xFF)) << (j * 8u);
                xq1 |= ((uint)((int)round(v1) & 0xFF)) << (j * 8u);
            }
            xs[x_g0 + 0u][xt] = xq0;
            xs[x_g0 + 1u][xt] = xq1;
#endif
        }

        GroupMemoryBarrierWithGroupSync();

        // ---- this block's 32 columns into both 8x4 micro-tiles, all in int32. The
        // staged B rows (ws) are read once per subtile from shared memory, so the
        // global B load above is amortised over 128 tokens instead of 64.
        [unroll]
        for (uint s = 0; s < 2; ++s)
        {
            const uint tb = t_base + s * TS;
            int dot[8][4];
            [unroll]
            for (uint i = 0; i < 8; ++i)
            {
                [unroll]
                for (uint j = 0; j < 4; ++j)
                {
                    dot[i][j] = 0;
                }
            }

            [unroll]
            for (uint g = 0; g < KG; ++g)
            {
#if I8_ABLATE_NO_LDS
                const int x0 = (int)(0x02020202u * (g + 1u) + tid + s);
                const int x1 = (int)(0x03030303u ^ (g * 5u + tid + s));
                const int x2 = (int)(0x04040404u + g * 9u + tid + s);
                const int x3 = (int)(0x05050505u ^ (g + tid + s));
#else
                const int x0 = (int)xs[g][tb + 0u];
                const int x1 = (int)xs[g][tb + 1u];
                const int x2 = (int)xs[g][tb + 2u];
                const int x3 = (int)xs[g][tb + 3u];
#endif
                [unroll]
                for (uint i = 0; i < 8; ++i)
                {
#if I8_ABLATE_NO_LDS
                    const int w = (int)(0x01010101u * (g + 2u) + i);
#else
                    const int w = (int)ws[g][r_base + i];
#endif
                    dot[i][0] = dot4add_i8packed(w, x0, dot[i][0]);
#if !I8_ABLATE_FEWER_DOTS
                    dot[i][1] = dot4add_i8packed(w, x1, dot[i][1]);
                    dot[i][2] = dot4add_i8packed(w, x2, dot[i][2]);
                    dot[i][3] = dot4add_i8packed(w, x3, dot[i][3]);
#endif
                }
            }

            // ---- one scale pair per output element per block
            [unroll]
            for (uint i = 0; i < 8; ++i)
            {
#if I8_ABLATE_NO_EPILOGUE
                acc[s][i][0] += (float)dot[i][0];
                acc[s][i][1] += (float)dot[i][1];
                acc[s][i][2] += (float)dot[i][2];
                acc[s][i][3] += (float)dot[i][3];
#else
                const float wsc_i = wsc[r_base + i];
                acc[s][i][0] += (float)dot[i][0] * (wsc_i * xsc[tb + 0u]);
                acc[s][i][1] += (float)dot[i][1] * (wsc_i * xsc[tb + 1u]);
                acc[s][i][2] += (float)dot[i][2] * (wsc_i * xsc[tb + 2u]);
                acc[s][i][3] += (float)dot[i][3] * (wsc_i * xsc[tb + 3u]);
#endif
            }
        }

        GroupMemoryBarrierWithGroupSync();

        wp = wp_next;
        wscale = wscale_next;
    }

    // acc[s][i][j] is row r_base+i, token (t_base+j) within subtile s. A split build
    // writes its partial tile into the [split][token][row] region instead of y.
    const uint out_base = (I8_KSPLITS > 1u) ? (gid.z * token_count * rows) : 0u;
    [unroll]
    for (uint s = 0; s < 2; ++s)
    {
        [unroll]
        for (uint i = 0; i < 8; ++i)
        {
            const uint row = row0 + r_base + i;
            if (row >= rows)
            {
                continue;
            }
            [unroll]
            for (uint j = 0; j < 4; ++j)
            {
                const uint tok = tok0 + s * TS + t_base + j;
                if (tok < token_count)
                {
                    yvec[out_base + tok * rows + row] = acc[s][i][j];
                }
            }
        }
    }
}
