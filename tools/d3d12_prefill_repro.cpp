#include <cmath>
#include <cstdint>
#include <cstdio>
#include <random>
#include <vector>
#include "zen/d3d12_backend.h"

static std::vector<std::uint8_t> make_q8(std::size_t rows, std::size_t cols, unsigned seed) {
    const std::size_t blocks = cols / 32;
    std::vector<std::uint8_t> w(rows * blocks * 34);
    std::mt19937 rng(seed);
    std::uniform_int_distribution<int> qd(-127, 127);
    const std::uint16_t halves[] = {0x1C00,0x2000,0x2200,0x2400,0x2600,0x2800,0x2A00,0x2C00};
    for (std::size_t r = 0; r < rows; ++r) {
        for (std::size_t b = 0; b < blocks; ++b) {
            std::uint8_t* blk = w.data() + (r * blocks + b) * 34;
            const std::uint16_t h = halves[b % 8];
            blk[0] = static_cast<std::uint8_t>(h & 0xFFu);
            blk[1] = static_cast<std::uint8_t>(h >> 8);
            for (std::size_t k = 0; k < 32; ++k)
                blk[2 + k] = static_cast<std::uint8_t>(static_cast<std::int8_t>(qd(rng)));
        }
    }
    return w;
}

int main() {
    if (!zen::d3d12::enabled()) { std::printf("SKIP\n"); return 77; }
    const std::size_t hidden = 64, ffn = 256, vocab = 32000, tokens = 16;
    const auto head = make_q8(vocab, hidden, 20261102);
    std::vector<float> x(hidden, 0.1f), gpu(vocab, 0.0f);

    for (int layer = 0; layer < 8; ++layer) {
        const auto gate = make_q8(ffn, hidden, 100 + layer*2);
        const auto up = make_q8(ffn, hidden, 101 + layer*2);
        std::vector<float> gate_y(tokens * ffn, 0.0f), up_y(tokens * ffn, 0.0f);
        std::vector<float> gemm_x(tokens * hidden, 0.125f);
        const zen::d3d12::GemmTask tasks[] = {{gate.data(), gate_y.data(), ffn}, {up.data(), up_y.data(), ffn}};
        bool ok = zen::d3d12::gemm_q8_0_batch(gemm_x.data(), tasks, 2, tokens, hidden);
        std::printf("gemm layer=%d ok=%d\n", layer, int(ok));
    }

    bool ok = zen::d3d12::gemv_q8_0(head.data(), x.data(), gpu.data(), vocab, hidden);
    std::size_t finite = 0; for (float v : gpu) if (std::isfinite(v)) ++finite;
    std::printf("lmhead ok=%d finite=%zu/%zu first=%g\n", int(ok), finite, vocab, gpu[0]);
    return (finite == vocab) ? 0 : 1;
}
