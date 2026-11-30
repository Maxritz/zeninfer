// zen_d3d12_gemv_batch_bench: prototype measurement for q8_0_gemv_batch.hlsl.
//
// One decode token streams the whole weight set, so B independent streams pay that read B
// times. The prototype reads each 32-byte block once and applies it to B activation
// vectors. This tool answers two questions in order, and it will not print a single
// timing number until the first one is settled:
//
//   1. Does the batched kernel produce the same values as the per-sequence GEMV? It
//      compares against zen::d3d12::gemv_q8_0, one call per stream, on every tensor of the
//      stack. Both kernels use the same lane-strided block order, so the expectation is
//      bit-identical output.
//   2. What does a token cost, single-stream versus batched? The single-stream pass is
//      measured here too, so the quoted 3.87 ms/token has a same-process control rather
//      than a number from another session.
//
// Usage: zen_d3d12_gemv_batch_bench [iters]
//   iters        timed iterations per measurement (default 3, min is reported)
// Env: ZEN_BACKEND=d3d12                 (required)
//      ZEN_D3D12_GEMV_BATCH=1            selects the batched kernel; without it the
//                                        batched call falls back to per-sequence and no
//                                        batched timing is reported.
//
// The stack is Llama-3.2-1B Q8_0's decode shapes - 16 layers of fused QKV (3072x2048),
// attention output (2048x2048), gate and up (8192x2048), down (2048x8192), plus the
// 128256x2048 lm_head - because that is the ~1.24 GB/token figure the prototype targets.
// Weights are synthetic (random Q8_0 blocks), which is enough for both correctness and
// bandwidth: the kernel's work does not depend on the values.

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#include "zen/d3d12_backend.h"

namespace {

using Clock = std::chrono::steady_clock;

double ms_since(Clock::time_point t) {
    return std::chrono::duration<double, std::milli>(Clock::now() - t).count();
}

// Q8_0: 32-element blocks of (fp16 scale, 32 int8). A cheap LCG fills the quant bytes;
// uniform_int_distribution over 1.2 GB of weights is minutes of setup for no signal.
void fill_q8(std::vector<std::uint8_t>& w, std::size_t rows, std::size_t cols,
             std::uint32_t seed) {
    const std::size_t bpr = cols / 32;
    w.assign(rows * bpr * 34, 0);
    std::uint32_t x = seed | 1u;
    for (std::uint8_t& b : w) {
        x = x * 1664525u + 1013904223u;
        b = static_cast<std::uint8_t>(x >> 24);
    }
    for (std::size_t r = 0; r < rows; ++r) {
        for (std::size_t b = 0; b < bpr; ++b) {
            std::uint8_t* blk = w.data() + (r * bpr + b) * 34;
            blk[0] = 0x00;  // small positive fp16 scale
            blk[1] = 0x2E;
        }
    }
}

struct Task {
    const std::uint8_t* w;
    std::size_t rows;
    std::size_t cols;
};

// fp16 -> fp32, for the CPU cross-check only.
float half_to_float(std::uint32_t h) {
    const std::uint32_t sign = (h >> 15) & 1u;
    const std::uint32_t exp = (h >> 10) & 0x1Fu;
    const std::uint32_t man = h & 0x3FFu;
    float v = 0.0f;
    if (exp == 0) {
        v = std::ldexp(static_cast<float>(man), -24);
    } else if (exp == 0x1F) {
        v = man ? std::nanf("") : INFINITY;
    } else {
        v = std::ldexp(static_cast<float>(1024u + man), static_cast<int>(exp) - 25);
    }
    return sign ? -v : v;
}

// Exact (fp64) dot of one row against one stream, straight from the Q8_0 bytes. This is
// the third opinion: if both GPU kernels sit at fp32-rounding distance from it, a
// disagreement between them is reassociation, not a broken mapping.
double cpu_dot(const std::uint8_t* w, const float* x, std::size_t row, std::size_t cols) {
    const std::size_t bpr = cols / 32;
    const std::uint8_t* rowp = w + row * bpr * 34;
    double acc = 0.0;
    for (std::size_t b = 0; b < bpr; ++b) {
        const std::uint8_t* blk = rowp + b * 34;
        const float scale = half_to_float(std::uint32_t(blk[0]) | (std::uint32_t(blk[1]) << 8));
        double part = 0.0;
        for (std::size_t j = 0; j < 32; ++j) {
            part += double(static_cast<std::int8_t>(blk[2 + j])) * double(x[b * 32 + j]);
        }
        acc += double(scale) * part;
    }
    return acc;
}

struct Stack {
    // Owns the weight bytes; the tasks point into these, so they must outlive them.
    std::vector<std::vector<std::uint8_t>> storage;
    std::vector<Task> tasks;
    std::size_t bytes = 0;
};

Stack build_decode_stack() {
    Stack s;
    const std::size_t layers = 16;
    const std::size_t hidden = 2048;
    const std::size_t ffn = 8192;
    const std::size_t qkv = 3072;   // 32 heads * 64
    const std::size_t head = 128256;  // vocab
    auto add = [&](std::size_t rows, std::size_t cols) {
        s.storage.emplace_back();
        fill_q8(s.storage.back(), rows, cols,
                static_cast<std::uint32_t>(s.storage.size() * 2654435761u));
        s.tasks.push_back(Task{s.storage.back().data(), rows, cols});
        s.bytes += s.storage.back().size();
    };
    for (std::size_t l = 0; l < layers; ++l) {
        add(qkv, hidden);
        add(hidden, hidden);
        add(ffn, hidden);
        add(ffn, hidden);
        add(hidden, ffn);
    }
    add(head, hidden);
    return s;
}

}  // namespace

int main(int argc, char** argv) {
    const int iters = argc > 1 ? std::atoi(argv[1]) : 3;
    const char* flag = std::getenv("ZEN_D3D12_GEMV_BATCH");
    const bool batched_on = flag && flag[0] == '1';

    if (!zen::d3d12::enabled()) {
        std::printf("SKIP: D3D12 backend is not selected - set ZEN_BACKEND=d3d12\n");
        return 77;
    }
    zen::d3d12::init();
    const zen::d3d12::AdapterInfo* ai = zen::d3d12::info();
    std::printf("gemv batch bench: adapter %s\n", ai && ai->name[0] ? ai->name : "(unknown)");
    std::printf("batched kernel: %s (ZEN_D3D12_GEMV_BATCH=%s)\n\n",
                batched_on ? "SELECTED" : "off - the batched call falls back per-sequence",
                flag ? flag : "(unset)");

    const Stack stack = build_decode_stack();
    const std::size_t tasks = stack.tasks.size();
    std::printf("stack: %zu tensors, %.0f MB of weights (Llama-3.2-1B Q8_0 decode shapes)\n",
                tasks, double(stack.bytes) / (1024.0 * 1024.0));
    std::printf("reference: zen::d3d12::gemv_q8_0, one call per stream\n\n");

    // Cold call per tensor pays the repack and the VRAM upload; none of it is timed.
    for (const Task& t : stack.tasks) {
        std::vector<float> x(t.cols, 0.125f), y(t.rows, 0.0f);
        if (!zen::d3d12::gemv_q8_0(t.w, x.data(), y.data(), t.rows, t.cols)) {
            std::printf("FAILED: reference GEMV rejected rows=%zu cols=%zu\n", t.rows, t.cols);
            return 1;
        }
    }

    int status = 0;
    for (const std::size_t batch : {std::size_t{8}, std::size_t{16}}) {
        std::printf("---- batch=%zu ----\n", batch);

        // ---- 1. correctness, before any timing is quoted
        static const char* const shape_names[] = {
            "qkv    3072x2048", "o      2048x2048", "gate   8192x2048",
            "up     8192x2048", "down   2048x8192", "lm_head 128256x2048"};
        struct VStats {
            double max_diff{};
            double max_ref{};
            std::size_t exact{};
            std::size_t total{};
            double cpu_ref_rel{};   // reference kernel vs fp64 CPU, worst sampled row
            double cpu_batch_rel{}; // batched kernel vs fp64 CPU, same rows
        };
        VStats vstats[6];
        std::vector<std::vector<float>> xs(tasks);
        std::vector<std::vector<float>> ys(tasks);
        double worst = 0.0;
        std::size_t compared = 0;
        std::size_t exact = 0;
        std::uint32_t seed = 0x9E3779B9u;
        for (std::size_t i = 0; i < tasks; ++i) {
            const Task& t = stack.tasks[i];
            xs[i].resize(batch * t.cols);
            for (float& v : xs[i]) {
                seed = seed * 1664525u + 1013904223u;
                v = (static_cast<float>(seed >> 8) / 16777216.0f) * 2.0f - 1.0f;
            }
            std::vector<float> ref(batch * t.rows, 0.0f);
            std::vector<float> got(batch * t.rows, 0.0f);
            for (std::size_t b = 0; b < batch; ++b) {
                if (!zen::d3d12::gemv_q8_0(t.w, xs[i].data() + b * t.cols,
                                           ref.data() + b * t.rows, t.rows, t.cols)) {
                    std::printf("FAILED: reference rejected rows=%zu cols=%zu\n", t.rows, t.cols);
                    return 1;
                }
            }
            if (!zen::d3d12::gemv_q8_0_batched(t.w, xs[i].data(), got.data(), batch, t.rows,
                                               t.cols)) {
                std::printf("FAILED: batched call rejected rows=%zu cols=%zu\n", t.rows, t.cols);
                return 1;
            }
            VStats& vs = vstats[i < 80 ? i % 5 : 5];
            for (std::size_t k = 0; k < ref.size(); ++k) {
                const double d = std::fabs(double(ref[k]) - double(got[k]));
                vs.max_diff = std::max(vs.max_diff, d);
                vs.max_ref = std::max(vs.max_ref, std::fabs(double(ref[k])));
                worst = std::max(worst, d);
                if (d == 0.0) { ++exact; ++vs.exact; }
                ++compared;
                ++vs.total;
            }
            // fp64 third opinion on four rows of one tensor per shape: are both kernels
            // at fp32-rounding distance from the exact dot, or is one of them wrong?
            if (i < 5 || i == 80) {
                for (std::size_t b = 0; b < batch; ++b) {
                    for (std::size_t r = 0; r < std::min<std::size_t>(4, t.rows); ++r) {
                        const double truth =
                            cpu_dot(t.w, xs[i].data() + b * t.cols, r, t.cols);
                        const double dref =
                            std::fabs(double(ref[b * t.rows + r]) - truth);
                        const double dbat =
                            std::fabs(double(got[b * t.rows + r]) - truth);
                        const double norm = std::max(std::fabs(truth), 1e-3);
                        vs.cpu_ref_rel = std::max(vs.cpu_ref_rel, dref / norm);
                        vs.cpu_batch_rel = std::max(vs.cpu_batch_rel, dbat / norm);
                    }
                }
            }
            ys[i] = std::move(got);  // sized once; the timed loop only writes into it
        }
        double worst_rel = 0.0;
        for (int k = 0; k < 6; ++k) {
            const VStats& vs = vstats[k];
            const double rel = vs.max_ref > 0.0 ? vs.max_diff / vs.max_ref : 0.0;
            worst_rel = std::max(worst_rel, rel);
            std::printf("  %-16s max|diff|=%.3e  max|ref|=%.3e  rel=%.2e  exact=%zu/%zu  "
                        "cpu-fp64: ref=%.2e batched=%.2e\n",
                        shape_names[k], vs.max_diff, vs.max_ref, rel, vs.exact, vs.total,
                        vs.cpu_ref_rel, vs.cpu_batch_rel);
        }
        std::printf("check: %zu values, %zu bit-identical, max|diff|=%.3e (%.2e of the "
                    "tensor magnitude) -> %s\n",
                    compared, exact, worst, worst_rel, worst_rel <= 1e-6 ? "MATCH" : "MISMATCH");
        if (worst_rel > 1e-6) {
            std::printf("refusing to time a kernel whose output disagrees with the reference\n\n");
            status = 1;
            continue;
        }
        if (!batched_on) {
            std::printf("batched kernel not selected: no batched timing to report\n\n");
            continue;
        }

        // ---- 2. timing: whole token, single-stream versus batched
        double best_ref = 1e9;
        for (int it = 0; it < iters; ++it) {
            const auto t0 = Clock::now();
            for (std::size_t i = 0; i < tasks; ++i) {
                const Task& t = stack.tasks[i];
                for (std::size_t b = 0; b < batch; ++b) {
                    zen::d3d12::gemv_q8_0(t.w, xs[i].data() + b * t.cols, ys[i].data() + b * t.rows,
                                          t.rows, t.cols);
                }
            }
            best_ref = std::min(best_ref, ms_since(t0));
        }
        double best_batched = 1e9;
        for (int it = 0; it < iters; ++it) {
            const auto t0 = Clock::now();
            for (std::size_t i = 0; i < tasks; ++i) {
                const Task& t = stack.tasks[i];
                zen::d3d12::gemv_q8_0_batched(t.w, xs[i].data(), ys[i].data(), batch, t.rows,
                                              t.cols);
            }
            best_batched = std::min(best_batched, ms_since(t0));
        }

        const double ref_token = best_ref / double(batch);
        const double batch_token = best_batched / double(batch);
        std::printf("per-sequence : %7.3f ms for %zu tokens = %6.3f ms/token\n", best_ref,
                    batch, ref_token);
        std::printf("batched      : %7.3f ms for %zu tokens = %6.3f ms/token  (%.2fx)\n",
                    best_batched, batch, batch_token, ref_token / batch_token);
        std::printf("vs 3.87 ms/token single-stream decode: %.2fx\n\n", 3.87 / batch_token);
    }

    return status;
}
