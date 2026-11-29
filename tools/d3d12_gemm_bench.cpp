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
//
// Repetition and spread: ffn-down at T=256 has measured 0.386 and 0.484 ms on the
// same binary minutes apart, wider than most effects worth chasing. So one
// invocation now takes RUNS spaced samples per shape and reports the MEDIAN with
// its min..max spread, and prints ffn_down/ffn_gate - a ratio whose two halves are
// measured in the same window, so a clock or power drop that moves every shape
// together cancels out. A shape whose spread exceeds SPREAD_LIMIT percent is
// marked UNSTABLE: quote the ratio, not the milliseconds.
//
// There is no in-process GPU core clock to record: D3D12 exposes none, and the
// Windows WMI/PDM counters on this driver report utilisation, not frequency. The
// gate shape is the clock proxy for that reason - it is the one row the KV and
// tile work must never move.

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <thread>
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

struct Stats {
    double median{};
    double lo{};
    double hi{};
    double spread_pct{};  // (hi - lo) / median
    bool unstable{};
};

Stats summarise(std::vector<double> v, double limit_pct) {
    Stats s;
    if (v.empty()) return s;
    std::sort(v.begin(), v.end());
    const std::size_t n = v.size();
    s.median = (n % 2) ? v[n / 2] : 0.5 * (v[n / 2 - 1] + v[n / 2]);
    s.lo = v.front();
    s.hi = v.back();
    s.spread_pct = s.median > 0.0 ? 100.0 * (s.hi - s.lo) / s.median : 0.0;
    s.unstable = s.spread_pct > limit_pct;
    return s;
}

}  // namespace

int main(int argc, char** argv) {
    const std::size_t tokens = argc > 1 ? static_cast<std::size_t>(std::atoi(argv[1])) : 128;
    const int iters = argc > 2 ? std::atoi(argv[2]) : 3;
    const std::size_t reps = argc > 3 ? static_cast<std::size_t>(std::atoi(argv[3])) : 20;
    const int runs = argc > 4 ? std::atoi(argv[4]) : 3;
    const unsigned spacing_s = [] {
        const char* e = std::getenv("BENCH_SPACING");
        return e ? static_cast<unsigned>(std::atoi(e)) : 8u;
    }();
    constexpr double kSpreadLimitPct = 5.0;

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

    // Init lazily here so the header can name the adapter and its budget; without
    // this the bench would report "(unknown)" because info() is only populated by
    // the first backend call, which has not happened yet.
    zen::d3d12::init();
    const zen::d3d12::AdapterInfo* ai = zen::d3d12::info();
    std::printf("bench tokens=%zu iters=%d reps=%zu runs=%d spacing=%us spread_limit=%.0f%%\n",
                tokens, iters, reps, runs, spacing_s, kSpreadLimitPct);
    std::printf("adapter %s", ai && ai->name[0] ? ai->name : "(unknown)");
    if (ai && ai->local_budget) {
        std::printf(" local_budget=%llu MiB in_use=%llu MiB",
                    (unsigned long long)(ai->local_budget >> 20),
                    (unsigned long long)(ai->local_usage >> 20));
    }
    std::printf("\n\n");

    std::mt19937 rng(7);
    double gate_median = 0.0;
    double down_median = 0.0;
    bool any_unstable = false;

    for (const auto& sh : shapes) {
        std::vector<std::uint8_t> w;
        fill_q8(w, sh.rows, sh.cols, rng);
        std::vector<float> x(tokens * sh.cols);
        std::uniform_real_distribution<float> d(-1.0f, 1.0f);
        for (float& v : x) v = d(rng);
        std::vector<float> y(tokens * sh.rows, 0.0f);

        // Cold call pays the repack + VRAM upload and is not part of any sample.
        if (!zen::d3d12::gemm_q8_0(w.data(), x.data(), y.data(), tokens, sh.rows, sh.cols)) {
            std::printf("%-9s rows=%-5zu cols=%-5zu FAILED (kernel unavailable)\n",
                        sh.name, sh.rows, sh.cols);
            continue;
        }

        std::vector<double> per_run;
        per_run.reserve(static_cast<std::size_t>(runs));
        zen::d3d12::GemmTiming timing{};
        for (int run = 0; run < runs; ++run) {
            if (run) std::this_thread::sleep_for(std::chrono::seconds(spacing_s));
            double best = 1e9;
            for (int i = 0; i < iters; ++i) {
                const auto t = Clock::now();
                if (!zen::d3d12::gemm_q8_0_timed(w.data(), x.data(), y.data(), tokens, sh.rows,
                                                 sh.cols, reps, &timing)) {
                    std::printf("%-9s failed on iter %d\n", sh.name, i);
                    return 1;
                }
                best = std::min(best, ms_since(t) / static_cast<double>(reps));
            }
            per_run.push_back(best);
        }

        const Stats s = summarise(per_run, kSpreadLimitPct);
        any_unstable = any_unstable || s.unstable;
        const double flops = 2.0 * double(tokens) * double(sh.rows) * double(sh.cols);
        const double tflops = flops / (s.median / 1000.0) / 1e12;
        if (std::strcmp(sh.name, "ffn_gate") == 0) gate_median = s.median;
        if (std::strcmp(sh.name, "ffn_down") == 0) down_median = s.median;

        std::printf("%-9s %5zux%-5zu t=%-4zu median=%7.3f ms (%6.2f TFLOP/s) "
                    "min=%6.3f max=%6.3f spread=%5.1f%%%s\n",
                    sh.name, sh.rows, sh.cols, tokens, s.median, tflops,
                    s.lo, s.hi, s.spread_pct, s.unstable ? "  UNSTABLE" : "");
    }

    if (gate_median > 0.0 && down_median > 0.0) {
        std::printf("\nffn_down / ffn_gate = %.3f  (clock-drift cancelling; "
                    "parity is 1.000 by arithmetic, above it the kernel is behind)\n",
                    down_median / gate_median);
    }
    if (any_unstable) {
        std::printf("at least one shape spread more than %.0f%%: quote the ratio, or "
                    "re-run when the machine is quieter\n", kSpreadLimitPct);
    }
    return 0;
}
