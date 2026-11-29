// Isolated Q8_0 GEMM benchmark at real prefill shapes.
//
// Prefill wall time conflates the kernel with layer orchestration, so tuning the
// kernel against it is guesswork. This calls gemm_q8_0 directly at the shapes
// Llama-3.2-1B uses and reports achieved TFLOP/s, which is the only number that
// says whether the inner loop or the memory system is the limit.
//
// Reference points for this model:
//   ffn_gate / ffn_up   8192 x 2048
//   ffn_down            2048 x 8192
//   attn_q              2048 x 2048
//   attn_output         2048 x 2048
//
// 128 tokens of prefill is 2 * 960M * 128 = 246 GFLOP, so 8000 tok/s means
// 16 ms, i.e. 15.4 TFLOP/s.
//
// Measurement note: a single call is dominated by things that are not the kernel -
// the host memcpy of x and y, and one queue round trip. Quartering the kernel's
// dot products used to move a single-call wall time by <10%, which made every
// tuning experiment unreadable. So the timed loop issues the dispatch REPS times
// inside one submission/timestamp bracket and divides: the host copy is paid once
// per REPS dispatches and the GPU never goes idle between them. `--reps` sets it.
//
// The timestamp bracket around a *group* of dispatches is the only bracket this
// tree trusts; the per-dispatch brackets collapse (see the plan's M0 section).

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

#include "zen/d3d12_backend.h"

namespace {

using Clock = std::chrono::steady_clock;

double ms_since(Clock::time_point t) {
    return std::chrono::duration<double, std::milli>(Clock::now() - t).count();
}

// Q8_0: 32-element blocks of (fp16 scale, 32 int8).
void fill_q8(std::vector<std::uint8_t>& w, std::size_t rows, std::size_t cols, std::mt19937& rng) {
    const std::size_t bpr = cols / 32;
    w.assign(rows * bpr * 34, 0);
    std::uniform_int_distribution<int> d(0, 255);
    for (std::uint8_t& b : w) b = static_cast<std::uint8_t>(d(rng));
    for (std::size_t r = 0; r < rows; ++r) {
        for (std::size_t b = 0; b < bpr; ++b) {
            std::uint8_t* blk = w.data() + (r * bpr + b) * 34;
            blk[0] = 0x00;  // small positive fp16 scale
            blk[1] = 0x2E;
        }
    }
}

}  // namespace

int main(int argc, char** argv) {
    const std::size_t tokens = argc > 1 ? static_cast<std::size_t>(std::atoi(argv[1])) : 128;
    const int iters = argc > 2 ? std::atoi(argv[2]) : 5;
    const std::size_t reps = argc > 3 ? static_cast<std::size_t>(std::atoi(argv[3])) : 20;

    if (!zen::d3d12::enabled()) {
        std::printf("SKIP: D3D12 backend is not selected - set ZEN_BACKEND=d3d12\n");
        return 77;
    }

    struct Shape { std::size_t rows, cols; const char* name; };
    const Shape shapes[] = {
        {8192, 2048, "ffn_gate"},
        {8192, 2048, "ffn_up"},
        {2048, 8192, "ffn_down"},
        {2048, 2048, "attn_q"},
    };

    std::mt19937 rng(7);
    double total_flops = 0.0, total_ms = 0.0, total_device_ms = 0.0;
    unsigned device_samples = 0;

    for (const auto& sh : shapes) {
        std::vector<std::uint8_t> w;
        fill_q8(w, sh.rows, sh.cols, rng);
        std::vector<float> x(tokens * sh.cols);
        std::uniform_real_distribution<float> d(-1.0f, 1.0f);
        for (float& v : x) v = d(rng);
        std::vector<float> y(tokens * sh.rows, 0.0f);

        // Cold call pays the repack + VRAM upload.
        if (!zen::d3d12::gemm_q8_0(w.data(), x.data(), y.data(), tokens, sh.rows, sh.cols)) {
            std::printf("%-9s rows=%-5zu cols=%-5zu FAILED (kernel unavailable)\n",
                        sh.name, sh.rows, sh.cols);
            continue;
        }

        zen::d3d12::GemmTiming timing{};
        double best_per_rep = 1e9;
        for (int i = 0; i < iters; ++i) {
            const auto t = Clock::now();
            if (!zen::d3d12::gemm_q8_0_timed(w.data(), x.data(), y.data(), tokens, sh.rows, sh.cols,
                                             reps, &timing)) {
                std::printf("%-9s failed on iter %d\n", sh.name, i);
                return 1;
            }
            const double per_rep = ms_since(t) / static_cast<double>(reps);
            best_per_rep = per_rep < best_per_rep ? per_rep : best_per_rep;
        }

        const double flops = 2.0 * double(tokens) * double(sh.rows) * double(sh.cols);
        const double tflops = flops / (best_per_rep / 1000.0) / 1e12;
        total_flops += flops;
        total_ms += best_per_rep;

        // Device stamp, when the bracket around the whole repetition group produced
        // one. This is the same quantity as best_per_rep minus the 1/reps host copy,
        // so a close agreement is the cross-check; a 0.00 here means "not measured".
        char dev[96];
        if (timing.samples != 0 && timing.dispatch_us > 0.0) {
            const double dev_ms = timing.dispatch_us / 1000.0;
            total_device_ms += dev_ms;
            ++device_samples;
            std::snprintf(dev, sizeof(dev), "device=%6.3f ms (%6.2f TFLOP/s)",
                          dev_ms, flops / (dev_ms / 1000.0) / 1e12);
        } else {
            std::snprintf(dev, sizeof(dev), "device=not measured");
        }
        std::printf("%-9s %5zux%-5zu t=%-4zu reps=%-3zu kernel=%7.3f ms (%6.2f TFLOP/s) %s\n",
                    sh.name, sh.rows, sh.cols, tokens, reps, best_per_rep, tflops, dev);
    }

    if (total_ms > 0) {
        std::printf("TOTAL kernel %7.3f ms -> %6.2f TFLOP/s (one layer's 4 big matmuls; "
                    "8000 tok/s needs ~15.4)\n",
                    total_ms, total_flops / (total_ms / 1000.0) / 1e12);
    }
    return 0;
}
