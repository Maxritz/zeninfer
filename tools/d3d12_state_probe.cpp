#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

#include "zen/d3d12_backend.h"

namespace {

std::vector<std::uint8_t> q8_weights(std::size_t rows, std::size_t cols, unsigned seed) {
    const std::size_t blocks = cols / 32;
    std::vector<std::uint8_t> w(rows * blocks * 34);
    std::mt19937 rng(seed);
    std::uniform_int_distribution<int> q(-127, 127);
    const std::uint16_t halves[] = {0x1C00, 0x2000, 0x2200, 0x2400,
                                    0x2600, 0x2800, 0x2A00, 0x2C00};
    for (std::size_t r = 0; r < rows; ++r) {
        for (std::size_t b = 0; b < blocks; ++b) {
            std::uint8_t* block = w.data() + (r * blocks + b) * 34;
            const std::uint16_t h = halves[b % 8];
            block[0] = static_cast<std::uint8_t>(h & 0xFFu);
            block[1] = static_cast<std::uint8_t>(h >> 8);
            for (std::size_t i = 0; i < 32; ++i) {
                block[2 + i] = static_cast<std::uint8_t>(static_cast<std::int8_t>(q(rng)));
            }
        }
    }
    return w;
}

bool check(const char* label, const std::vector<std::uint8_t>& head,
           const std::vector<float>& x, std::size_t rows, std::size_t cols) {
    std::vector<float> y(rows, -999.0f);
    const bool ok = zen::d3d12::gemv_q8_0(head.data(), x.data(), y.data(), rows, cols);
    std::size_t finite = 0;
    for (float v : y) if (std::isfinite(v)) ++finite;
    std::printf("%-18s ok=%d finite=%zu/%zu first=%g\n", label, int(ok), finite, rows, y[0]);
    std::fflush(stdout);
    return ok && finite == rows;
}

}  // namespace

int main(int argc, char** argv) {
    std::string mode = argc > 1 ? argv[1] : "none";
    if (!zen::d3d12::enabled()) { std::printf("SKIP\n"); return 77; }

    constexpr std::size_t hidden = 64;
    constexpr std::size_t ffn = 256;
    constexpr std::size_t heads = 16;
    constexpr std::size_t kv_heads = 16;
    constexpr std::size_t head_dim = 4;
    constexpr std::size_t layers = 8;
    constexpr std::size_t tokens = 16;
    constexpr std::size_t vocab = 32000;

    const auto head = q8_weights(vocab, hidden, 20261102);
    std::mt19937 xrng(20261102);
    std::uniform_real_distribution<float> xdist(-1.0f, 1.0f);
    std::vector<float> x(hidden);
    for (float& v : x) v = xdist(xrng);
    std::vector<float> logits(vocab, -999.0f);

    bool all_ok = true;
    all_ok &= check("baseline", head, x, vocab, hidden);

    if (mode == "gemm" || mode == "both") {
        const auto gate = q8_weights(ffn, hidden, 2);
        const auto up = q8_weights(ffn, hidden, 3);
        std::vector<float> gate_y(tokens * ffn, 0.0f), up_y(tokens * ffn, 0.0f);
        std::vector<float> gemm_x(tokens * hidden, 0.125f);
        const zen::d3d12::GemmTask tasks[] = {
            {gate.data(), gate_y.data(), ffn},
            {up.data(), up_y.data(), ffn},
        };
        const bool ok = zen::d3d12::gemm_q8_0_batch(gemm_x.data(), tasks, 2, tokens, hidden);
        std::printf("gemm_batch         ok=%d\n", int(ok));
        std::fflush(stdout);
        all_ok &= check("after-gemm", head, x, vocab, hidden);
    }

    if (mode == "pipeline" || mode == "both") {
        const auto q_w = q8_weights(hidden, hidden, 4);
        const auto k_w = q8_weights(hidden, hidden, 5);
        const auto v_w = q8_weights(hidden, hidden, 6);
        const auto o_w = q8_weights(hidden, hidden, 7);
        const auto gate = q8_weights(ffn, hidden, 2);
        const auto up = q8_weights(ffn, hidden, 3);
        const auto down_w = q8_weights(hidden, ffn, 8);
        const auto attn_norm = std::vector<float>(hidden, 1.0f);
        const auto ffn_norm = std::vector<float>(hidden, 1.0f);
        const auto out_norm = std::vector<float>(hidden, 1.0f);
        const auto cos = std::vector<float>{1.0f, 0.0f};
        const auto sin = std::vector<float>{0.0f, 1.0f};
        if (!zen::d3d12::kv_cache_configure(layers, 8192, kv_heads, head_dim)) {
            std::printf("kv_cache_configure failed\n");
            return 1;
        }
        zen::d3d12::LmHeadFuse lm{};
        lm.output_norm_w = out_norm.data();
        lm.lm_head_w = head.data();
        lm.vocab_rows = vocab;
        lm.epsilon = 1e-5f;
        lm.logits = logits.data();
        std::vector<zen::d3d12::LayerDecodeParams> params(layers);
        for (std::size_t l = 0; l < layers; ++l) {
            auto& p = params[l];
            p.q_w = q_w.data(); p.k_w = k_w.data(); p.v_w = v_w.data(); p.o_w = o_w.data();
            p.gate_w = gate.data(); p.up_w = up.data(); p.down_w = down_w.data();
            p.attn_norm_w = attn_norm.data(); p.ffn_norm_w = ffn_norm.data();
            p.cos = cos.data(); p.sin = sin.data(); p.pairs = 2;
            p.layer = l; p.pos = l; p.first_pos = 0;
        }
        std::vector<float> state = x;
        const bool ok = zen::d3d12::layer_decode_pipeline(
            params.data(), params.size(), state.data(), state.data(), hidden, heads, kv_heads,
            head_dim, ffn, 1e-5f, &lm);
        std::size_t lfinite = 0;
        for (float v : logits) if (std::isfinite(v)) ++lfinite;
        std::printf("pipeline           ok=%d fused=%d logits_finite=%zu/%zu first=%g\n",
                    int(ok), int(lm.fused), lfinite, vocab, logits[0]);
        std::fflush(stdout);
        all_ok &= ok;
        all_ok &= check("after-pipeline", head, x, vocab, hidden);
    }

    std::printf("RESULT: %s\n", all_ok ? "PASS" : "FAIL");
    return all_ok ? 0 : 1;
}
