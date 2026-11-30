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
//
// Run log: every invocation appends one JSON object per (shape, tokens) to
// bench-results/bench.jsonl next to the source tree, or to $BENCH_LOG when that is
// set. ffn_down at T=512 has been quoted from 1.27 to 5.4 ms for the same kernel in
// different sessions, and a wall of terminal text cannot settle which of those was
// real. A record can: each line carries the UTC timestamp, the commit, whether the
// tree was dirty, the adapter and its local budget, the clock probe, the kernel
// knobs the environment selected, and the samples the median came from. Two
// sessions are then compared by querying the file rather than by memory, e.g.
//
//   jq -r 'select(.shape=="ffn_down" and .tokens==512)
//          | [.ts,.commit,.clock_mhz,.median_ms,.spread_pct] | @tsv' \
//     bench-results/bench.jsonl | tail -20

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cctype>
#include <ctime>
#include <filesystem>
#include <random>
#include <string>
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

std::string json_escape(const std::string& in) {
    std::string out;
    out.reserve(in.size() + 2);
    out.push_back('"');
    for (const char c : in) {
        switch (c) {
        case '"': out += "\\\""; break;
        case '\\': out += "\\\\"; break;
        case '\n': out += "\\n"; break;
        case '\r': out += "\\r"; break;
        case '\t': out += "\\t"; break;
        default:
            if (static_cast<unsigned char>(c) < 0x20) {
                char buf[8];
                std::snprintf(buf, sizeof buf, "\\u%04x", c & 0xFF);
                out += buf;
            } else {
                out.push_back(c);
            }
        }
    }
    out.push_back('"');
    return out;
}

std::string number(double v, const char* fmt) {
    char buf[64];
    std::snprintf(buf, sizeof buf, fmt, v);
    return buf;
}

std::string utc_iso8601() {
    const std::time_t t = std::chrono::system_clock::to_time_t(std::chrono::system_clock::now());
    std::tm tm{};
#ifdef _WIN32
    gmtime_s(&tm, &t);
#else
    gmtime_r(&t, &tm);
#endif
    char buf[32];
    std::strftime(buf, sizeof buf, "%Y-%m-%dT%H:%M:%SZ", &tm);
    return buf;
}

// First line of a command's output, trailing whitespace removed; empty when the
// command is missing or fails. Used for git and for the optional clock probe, so
// stderr is discarded rather than mixed into the captured text.
std::string run_capture(const std::string& cmd) {
#ifdef _WIN32
    const std::string full = cmd + " 2>NUL";
    FILE* p = _popen(full.c_str(), "r");
#else
    const std::string full = cmd + " 2>/dev/null";
    FILE* p = popen(full.c_str(), "r");
#endif
    if (!p) return {};
    std::string text;
    char buf[256];
    while (std::fgets(buf, sizeof buf, p)) text += buf;
#ifdef _WIN32
    _pclose(p);
#else
    pclose(p);
#endif
    const auto nl = text.find('\n');
    if (nl != std::string::npos) text.resize(nl);
    while (!text.empty() && (text.back() == '\r' || text.back() == ' ' || text.back() == '\t')) {
        text.pop_back();
    }
    return text;
}

struct GitState {
    std::string commit = "unknown";
    bool dirty = false;
};

GitState git_state() {
    GitState g;
    const std::string head = run_capture("git rev-parse --short=12 HEAD");
    bool hex = head.size() >= 7 && head.size() <= 40;
    for (const char c : head) {
        if (!std::isxdigit(static_cast<unsigned char>(c))) hex = false;
    }
    if (hex) g.commit = head;
    g.dirty = !run_capture("git status --porcelain").empty();
    return g;
}

// Core clock when a vendor tool can be asked. D3D12 exposes none and this driver's
// WMI counters report utilisation rather than frequency (see the header), so the
// field stays null on those setups and the gate row is the recorded clock proxy.
double gpu_clock_mhz(std::string* source) {
    const std::string smi = run_capture("nvidia-smi --query-gpu=clocks.sm --format=csv,noheader,nounits");
    if (!smi.empty()) {
        try {
            const double mhz = std::stod(smi);
            if (mhz > 0.0) {
                *source = "nvidia-smi clocks.sm";
                return mhz;
            }
        } catch (...) {
        }
    }
    *source = "unavailable";
    return 0.0;
}

std::string run_log_path() {
    if (const char* e = std::getenv("BENCH_LOG")) {
        if (e[0]) return e;
    }
    const std::string root = run_capture("git rev-parse --show-toplevel");
    if (!root.empty()) return root + "/bench-results/bench.jsonl";
    return "bench-results/bench.jsonl";
}

// One record per shape and token count, so a history query does not have to join.
struct LogRow {
    const char* shape{};
    std::size_t rows{};
    std::size_t cols{};
    std::size_t tokens{};
    Stats stats{};
    double tflops{};
    std::vector<double> samples{};
};

struct RunMeta {
    std::string timestamp;
    long long unix_ms{};
    GitState git{};
    std::string adapter = "(unknown)";
    long long mem_used_mib{};
    long long mem_budget_mib{};
    double clock_mhz{};
    std::string clock_source = "unavailable";
    std::size_t tokens{};
    int iters{};
    std::size_t reps{};
    int runs{};
    unsigned spacing_s{};
    double spread_limit_pct{};
    double gate_median_ms{};
};

bool append_run_log(const std::string& path, const RunMeta& m, const std::vector<LogRow>& rows) {
    std::error_code ec;
    const std::filesystem::path p(path);
    if (p.has_parent_path()) std::filesystem::create_directories(p.parent_path(), ec);
    FILE* f = std::fopen(path.c_str(), "ab");
    if (!f) return false;

    const char* keys[] = {"ZEN_BACKEND", "ZEN_D3D12_GEMM_I8", "ZEN_D3D12_GEMM_I8_SPLITK",
                          "ZEN_D3D12_DP4A", "ZEN_D3D12_GEMM_T", "ZEN_D3D12_GEMM_V3",
                          "ZEN_D3D12_GEMM_FUSED", "ZEN_D3D12_NO_READBACK"};
    std::string env;
    for (const char* k : keys) {
        const char* v = std::getenv(k);
        if (!v) continue;
        if (!env.empty()) env += ',';
        env += json_escape(k) + ":" + json_escape(v);
    }

    std::string prefix = "{\"schema\":\"zen-bench/1\"";
    prefix += ",\"ts\":" + json_escape(m.timestamp);
    prefix += ",\"unix_ms\":" + std::to_string(m.unix_ms);
    prefix += ",\"commit\":" + json_escape(m.git.commit);
    prefix += ",\"dirty\":" + std::string(m.git.dirty ? "true" : "false");
    prefix += ",\"adapter\":" + json_escape(m.adapter);
    prefix += ",\"mem_used_mib\":" + std::to_string(m.mem_used_mib);
    prefix += ",\"mem_budget_mib\":" + std::to_string(m.mem_budget_mib);
    prefix += ",\"clock_mhz\":" +
              (m.clock_mhz > 0.0 ? number(m.clock_mhz, "%.1f") : std::string("null"));
    prefix += ",\"clock_source\":" + json_escape(m.clock_source);
    prefix += ",\"env\":{" + env + "}";
    prefix += ",\"tokens\":" + std::to_string(m.tokens);
    prefix += ",\"iters\":" + std::to_string(m.iters);
    prefix += ",\"reps\":" + std::to_string(m.reps);
    prefix += ",\"runs\":" + std::to_string(m.runs);
    prefix += ",\"spacing_s\":" + std::to_string(m.spacing_s);
    prefix += ",\"spread_limit_pct\":" + number(m.spread_limit_pct, "%.0f");
    prefix += ",\"gate_median_ms\":" +
              (m.gate_median_ms > 0.0 ? number(m.gate_median_ms, "%.4f") : std::string("null"));

    std::size_t written = 0;
    for (const LogRow& r : rows) {
        std::string line = prefix;
        line += ",\"shape\":" + json_escape(r.shape);
        line += ",\"rows\":" + std::to_string(r.rows);
        line += ",\"cols\":" + std::to_string(r.cols);
        line += ",\"median_ms\":" + number(r.stats.median, "%.4f");
        line += ",\"tflops\":" + number(r.tflops, "%.2f");
        line += ",\"min_ms\":" + number(r.stats.lo, "%.4f");
        line += ",\"max_ms\":" + number(r.stats.hi, "%.4f");
        line += ",\"spread_pct\":" + number(r.stats.spread_pct, "%.1f");
        line += ",\"unstable\":" + std::string(r.stats.unstable ? "true" : "false");
        line += ",\"samples_ms\":[";
        for (std::size_t i = 0; i < r.samples.size(); ++i) {
            if (i) line += ',';
            line += number(r.samples[i], "%.4f");
        }
        line += "]}\n";
        if (std::fwrite(line.data(), 1, line.size(), f) == line.size()) ++written;
    }
    std::fclose(f);
    return written == rows.size() && !rows.empty();
}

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
    // big8192 is the control for ffn-down's collapse: same 8192-deep K as down,
    // but 8192 rows instead of 2048. attn_q is the other control - same 2048 rows
    // and the same 16x4 workgroup grid at T=512, but a quarter of the K extent.
    // Between them, K and row count are separated.
    const Shape shapes[] = {
        {8192, 2048, "ffn_gate"},
        {8192, 2048, "ffn_up"},
        {2048, 8192, "ffn_down"},
        // down_half is down with the K extent halved and its rows and grid unchanged:
        // if its cost is half of ffn_down's the kernel scales with the activation
        // stream, and if it matches, the cost is per token tile rather than per column.
        {2048, 4096, "down_half"},
        // down_wide is ffn_down with twice the row tiles and the same K stride: if it
        // costs 2x down the per-workgroup cost is set by the K=8192 activation stride
        // and more parallelism cannot help; if it costs less, the 64-workgroup grid is
        // the limit and a split-K would.
        {4096, 8192, "down_wide"},
        {2048, 2048, "attn_q"},
        {8192, 8192, "big8192"},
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

    RunMeta meta;
    meta.timestamp = utc_iso8601();
    meta.unix_ms = std::chrono::duration_cast<std::chrono::milliseconds>(
                       std::chrono::system_clock::now().time_since_epoch())
                       .count();
    meta.git = git_state();
    if (ai && ai->name[0]) meta.adapter = ai->name;
    if (ai && ai->local_budget) {
        meta.mem_budget_mib = static_cast<long long>(ai->local_budget >> 20);
        meta.mem_used_mib = static_cast<long long>(ai->local_usage >> 20);
    }
    meta.clock_mhz = gpu_clock_mhz(&meta.clock_source);
    meta.tokens = tokens;
    meta.iters = iters;
    meta.reps = reps;
    meta.runs = runs;
    meta.spacing_s = spacing_s;
    meta.spread_limit_pct = kSpreadLimitPct;

    std::mt19937 rng(7);
    std::vector<LogRow> rows;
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
        rows.push_back(LogRow{sh.name, sh.rows, sh.cols, tokens, s, tflops, per_run});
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

    meta.gate_median_ms = gate_median;
    const std::string log = run_log_path();
    if (!rows.empty()) {
        if (append_run_log(log, meta, rows)) {
            std::printf("logged %zu rows to %s\n", rows.size(), log.c_str());
        } else {
            std::fprintf(stderr, "WARNING: could not append the run log at %s\n",
                         log.c_str());
        }
    }
    return 0;
}
