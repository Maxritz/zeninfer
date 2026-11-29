// ZenInfer D3D12 backend: Q8_0 batched matrix product, DP4A variant (opt-in).
//
// Tile-token rewrite: the original kernel accumulated all BLOCK_T tokens in a
// single float acc[BLOCK_T] array per thread (32 registers of live state), which
// limited occupancy. This version tiles the token dimension into TILE_T-sized
// chunks, accumulating only TILE_T floats at a time. Each tile processes the
// full weight-block range and finalises (warp sum + store) before the next tile,
// so register live-state drops from 32 to TILE_T floats. The tradeoff is that
// weight blocks are re-read once per token tile.
//
// Requires Shader Model 6.4 for dot4add_i8packed.

cbuffer GemmParams : register(b0)
{
    uint rows;
    uint blocks_per_row;
    uint token_count;
    uint tokens_per_tile;
};

ByteAddressBuffer         qbuf   : register(t0);
StructuredBuffer<float>   sbuf   : register(t1);
ByteAddressBuffer         xraw   : register(t2);
StructuredBuffer<float>   xscale : register(t3);
RWStructuredBuffer<float> yvec   : register(u0);

#define ROWS_PER_GROUP 32u
#define BLOCK_T         32u    // tokens per dispatch group (unchanged for output layout)
#define TILE_T           8u    // tokens accumulated per tile (register pressure)
#define BLOCKS_PER_ITER  4u
#define CHUNK_BLOCKS     8u
#define CHUNK_COLS     (CHUNK_BLOCKS * 32u)
#define CHUNK_WORDS    (CHUNK_COLS / 4u)

// TILE_T tokens x CHUNK_WORDS words.
groupshared uint xpk[TILE_T][CHUNK_WORDS];

float warp32_sum(float v, uint lane)
{
    const uint base = WaveGetLaneIndex() - lane;
    [unroll]
    for (uint s = 16u; s > 0u; s >>= 1u)
    {
        const float other = WaveReadLaneAt(v, base + ((lane + s) & 31u));
        if (lane + s < 32u)
        {
            v += other;
        }
    }
    return v;
}

[numthreads(1024, 1, 1)]
void GemmQ8_0Dp4a(uint3 gid : SV_GroupID, uint tid : SV_GroupThreadID)
{
    const uint warp = tid >> 5u;
    const uint lane = tid & 31u;
    const uint row  = gid.x * ROWS_PER_GROUP + warp;
    const bool active = row < rows;

    const uint chunks  = (blocks_per_row + CHUNK_BLOCKS - 1u) / CHUNK_BLOCKS;
    const uint tgroups = (token_count + BLOCK_T - 1u) / BLOCK_T;
    const uint byte_off = (lane % 8u) * 4u;
    const uint blk_in_iter = lane / 8u;

    const uint tiles_per_group = BLOCK_T / TILE_T;

    for (uint tg = 0; tg < tgroups; ++tg)
    {
        const uint tbase = tg * BLOCK_T;

        for (uint tile = 0; tile < tiles_per_group; ++tile)
        {
            const uint tile_tbase = tbase + tile * TILE_T;

            float acc[TILE_T];
            [unroll]
            for (uint t = 0; t < TILE_T; ++t)
            {
                acc[t] = 0.0f;
            }

            for (uint chunk = 0; chunk < chunks; ++chunk)
            {
                const uint b0 = chunk * CHUNK_BLOCKS;

                // Stage this tile's token slab.
                for (uint i = tid; i < TILE_T * CHUNK_WORDS; i += 1024u)
                {
                    const uint t   = i / CHUNK_WORDS;
                    const uint w   = i % CHUNK_WORDS;
                    const uint tok = tile_tbase + t;
                    uint packed = 0u;
                    if (tok < token_count)
                    {
                        const uint col = (b0 * 32u) + w * 4u;
                        if (col + 4u <= blocks_per_row * 32u)
                        {
                            packed = xraw.Load<uint>(tok * blocks_per_row * 32u + col);
                        }
                    }
                    xpk[t][w] = packed;
                }
                GroupMemoryBarrierWithGroupSync();

                if (active)
                {
                    const uint b_end = min(blocks_per_row, b0 + CHUNK_BLOCKS);
                    for (uint b = b0; b < b_end; b += BLOCKS_PER_ITER)
                    {
                        const uint blk = b + blk_in_iter;
                        if (blk >= b_end) break;

                        const uint  qoff  = (row * blocks_per_row + blk) * 32u + byte_off;
                        const uint  q     = qbuf.Load<uint>(qoff);
                        const float scale = sbuf[row * blocks_per_row + blk];
                        const uint  w     = (blk - b0) * 8u + (lane % 8u);

                        [unroll]
                        for (uint tt = 0; tt < TILE_T; ++tt)
                        {
                            acc[tt] += (float)dot4add_i8packed(q, xpk[tt][w], 0) * scale;
                        }
                    }
                }
                GroupMemoryBarrierWithGroupSync();
            }

            // Finalise this tile.
            [unroll]
            for (uint tt = 0; tt < TILE_T; ++tt)
            {
                const uint tok = tile_tbase + tt;
                if (tok >= token_count) break;
                const float total = warp32_sum(acc[tt], lane);
                if (lane == 0u && active)
                {
                    yvec[tok * rows + row] = total * xscale[tok];
                }
            }
        }
    }
}
