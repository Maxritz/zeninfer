// Component-level tracer for the Sherlock workflow.
//
// Prefill and decode are separate measurements because they have different
// bottlenecks, and one end-to-end PERF line cannot tell them apart. This runs each
// phase in isolation, resets the diagnostic counters between them, and prints the
// per-component table plus the backend's own counters.
//
// It also measures an instrumentation floor: the same number of empty scopes
// pushed through the same begin/end path. Any component whose measured cost sits
// below that floor is noise, not signal, and reporting it as a bottleneck would be
// wrong.
//
// Usage: zen_sherlock model.gguf [prefill_tokens] [decode_tokens]
//        ZEN_D3D12=1 selects the GPU backend; unset selects CPU. The BASELINE header
//        reports the backend that actually ran (adapter name and VRAM when a device
//        opened), never the one that was merely requested.

#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

#include "zen/diagnostics.h"
#include "zen/model_runtime.h"
#if defined(ZEN_HAS_D3D12)
#include "zen/d3d12_backend.h"
#endif

namespace {

using Clock = std::chrono::steady_clock;

double ms_since(Clock::time_point t) {
    return std::chrono::duration<double, std::milli>(Clock::now() - t).count();
}

// 64-bit FNV-1a over raw bytes. Comparing two builds needs a value that covers
// every float and every token id; printing a handful of logits would miss a
// one-ULP difference in the one that changed.
std::uint64_t fnv1a(const void* data, std::size_t bytes) {
    const auto* p = static_cast<const std::uint8_t*>(data);
    std::uint64_t h = 1469598103934665603ull;
    for (std::size_t i = 0; i < bytes; ++i) {
        h ^= p[i];
        h *= 1099511628211ull;
    }
    return h;
}

// Push N empty scopes through the same instrumentation path so the measurement
// overhead itself is known.
double instrumentation_floor_us(std::size_t n) {
    const auto t0 = Clock::now();
    for (std::size_t i = 0; i < n; ++i) {
        zen::diag::Scope s("__floor__", zen::diag::Phase::compute);
    }
    const double total = std::chrono::duration<double, std::micro>(Clock::now() - t0).count();
    return n ? total / double(n) : 0.0;
}

}  // namespace

int main(int argc, char** argv) {
    if (argc < 2) {
        std::fprintf(stderr, "usage: zen_sherlock model.gguf [prefill_tokens] [decode_tokens]\n");
        return 2;
    }
    const std::size_t prefill_tokens =
        argc > 2 ? static_cast<std::size_t>(std::atoi(argv[2])) : 128;
    const std::size_t decode_tokens =
        argc > 3 ? static_cast<std::size_t>(std::atoi(argv[3])) : 32;

    std::string error;
    auto runtime = zen::runtime::load_model_runtime(argv[1], nullptr, &error);
    if (!runtime) {
        std::fprintf(stderr, "load failed: %s\n", error.c_str());
        return 1;
    }

    std::vector<std::uint32_t> ids;
    if (!runtime->tokenize("Once upon a time", ids) || ids.empty()) {
        std::fprintf(stderr, "tokenize failed\n");
        return 1;
    }
    std::vector<std::uint32_t> prompt;
    for (std::size_t i = 0; i < prefill_tokens; ++i) {
        prompt.push_back(ids[i % ids.size()]);
    }


    // Warm-up: forces the one-off weight repack/upload and fills the page cache,
    // so neither phase is charged for cold-start residency.
    {
        zen::runtime::Generation warm;
        auto p = prompt;
        p.back() = (p.back() + 97u) % runtime->config().vocab;
        if (!runtime->generate(p, 2, warm, &error)) {
            std::fprintf(stderr, "warmup failed: %s\n", error.c_str());
            return 1;
        }
    }

    zen::diag::set_trace_enabled(true);

    // ---- Prefill: one call, one token out, so decode does not contaminate it.
    zen::diag::reset_trace();
    zen::runtime::Generation pre;
    const auto t_pre = Clock::now();
    {
        auto p = prompt;
        p.back() = (p.back() + 11u) % runtime->config().vocab;  // avoid prefix cache
        if (!runtime->generate(p, 1, pre, &error)) {
            std::fprintf(stderr, "prefill failed: %s\n", error.c_str());
            return 1;
        }
    }
    const double prefill_outer = ms_since(t_pre);
    // generate(p, 1) also runs one decode token and the prefix-cache clone, so the
    // outer wall is not a prefill figure. The runtime stamps the prefill span itself:
    // prompt setup through the batched pass. Report that as the prefill time and keep
    // the outer wall alongside it, so the difference stays visible instead of being
    // charged to prefill (it used to read ~4 ms/128 tokens high).
    const double prefill_wall = pre.prefill_ms > 0.0 ? pre.prefill_ms : prefill_outer;
    std::ostringstream prefill_trace;
    zen::diag::print_trace(prefill_trace);

    // ---- Decode: second call on the identical prompt hits the prefix cache, so
    // only the decode loop is measured.
    zen::diag::reset_trace();
    zen::runtime::Generation dec;
    const auto t_dec = Clock::now();
    if (!runtime->generate(prompt, decode_tokens, dec, &error)) {
        std::fprintf(stderr, "decode failed: %s\n", error.c_str());
        return 1;
    }
    const double decode_wall = ms_since(t_dec);
    const std::size_t decode_steps = dec.token_ids.empty() ? 0 : dec.token_ids.size() - 1;
    // Use the runtime's own decode span when present: the outer wall also
    // covers the prefix-cache re-append of the prompt, which inflates the
    // per-token figure by roughly one prefill and hid the true 85-90 tok/s
    // decode rate behind a ~37 tok/s headline.
    const double decode_measured = dec.decode_ms > 0.0 ? dec.decode_ms : decode_wall;

    // What the backend actually did, not what was asked of it. enabled() only reports
    // the opt-in state and is true even when the device never opened, so reading it
    // before the first generate() (as this did) labelled a failed device "D3D12 GPU"
    // and left its CPU numbers to be read as slow-GPU numbers. info() only returns a
    // non-null pointer once a device has really been created, so it is the honest
    // source; it is read here, after both phases have run.
#if defined(ZEN_HAS_D3D12)
    // Both facts are needed: the backend has to be selected (enabled() is false under
    // ZEN_BACKEND=cpu even though a device may have been probed) and a device has to
    // exist (info() is null when device creation failed).
    const bool device_selected = zen::d3d12::enabled();
    const zen::d3d12::AdapterInfo* adapter = device_selected ? zen::d3d12::info() : nullptr;
    const bool gpu = device_selected && adapter != nullptr;
#else
    const bool device_selected = false;
    const zen::d3d12::AdapterInfo* adapter = nullptr;
    const bool gpu = false;
#endif
    if (gpu) {
        std::printf("\n================ BASELINE (D3D12 GPU: %s, %llu MB VRAM, feature level %d.%d) "
                    "================\n",
                    adapter->name[0] ? adapter->name : "unnamed adapter",
                    static_cast<unsigned long long>(adapter->dedicated_vram / (1024ull * 1024ull)),
                    adapter->feature_level / 10, adapter->feature_level % 10);
    } else {
#if defined(ZEN_HAS_D3D12)
        if (device_selected) {
            std::printf("\n================ BASELINE (CPU: D3D12 backend requested, NO DEVICE OPENED) "
                        "================\n");
            std::printf("every number below is a CPU number; see the [d3d12] warnings on stderr\n");
        } else
#endif
        {
            std::printf("\n================ BASELINE (CPU) ================\n");
        }
    }
    std::printf("prefill  tokens=%-4zu  wall=%8.2f ms  %8.1f tok/s  (outer %.2f ms incl. one decode token)\n",
                prefill_tokens, prefill_wall,
                double(prefill_tokens) * 1000.0 / prefill_wall, prefill_outer);
    std::printf("decode   tokens=%-4zu  wall=%8.2f ms  %8.1f tok/s  (%.2f ms/token)\n",
                decode_steps, decode_measured,
                decode_steps ? double(decode_steps) * 1000.0 / decode_measured : 0.0,
                decode_steps ? decode_measured / double(decode_steps) : 0.0);
    std::printf("floor: %.3f us per empty scope (any row below this is noise)\n",
                instrumentation_floor_us(2000));

    std::printf("\n---------------- PREFILL components ----------------\n");
    {
        std::printf("%s", prefill_trace.str().c_str());
    }

    // Re-run the decode trace on its own so the table is decode-only.
    zen::diag::reset_trace();
    {
        zen::runtime::Generation d2;
        runtime->generate(prompt, decode_tokens, d2, &error);
    }
    std::printf("\n---------------- DECODE components -----------------\n");
    {
        std::ostringstream o;
        zen::diag::print_trace(o);
        std::printf("%s", o.str().c_str());
    }

#if defined(ZEN_HAS_D3D12)
    if (gpu) {
        const zen::d3d12::Stats& st = zen::d3d12::stats();
        std::printf("\n---------------- D3D12 counters -------------------\n");
        // gpu= is the pre-existing bracket sum, which more than one bracket can feed for
        // a single list. stamped= is timestamped GPU work tiled once per layer, so
        // stamped vs wait is the kernel-versus-submission split that can be trusted.
        std::printf("weights_resident=%llu MB submits=%llu dispatches=%llu "
                    "queue=%llu us wait=%llu us gpu=%llu us stamped=%llu us fallbacks=%llu\n",
                    static_cast<unsigned long long>(st.weight_bytes / (1024ull * 1024ull)),
                    static_cast<unsigned long long>(st.submits),
                    static_cast<unsigned long long>(st.dispatches),
                    static_cast<unsigned long long>(st.queue_us),
                    static_cast<unsigned long long>(st.wait_us),
                    static_cast<unsigned long long>(st.gpu_us),
                    static_cast<unsigned long long>(st.stamped_us),
                    static_cast<unsigned long long>(st.fallbacks));
        zen::d3d12::trace_report();
    }
#endif
    // Cross-build fingerprint: for the same model and prompt, two builds of this
    // tree must return bit-identical logits and token ids. Anything P0 touches
    // (scratch reuse, prefetch ordering) is allowed to change timing, never values.
    std::printf("\n---------------- cross-build fingerprint ----------\n");
    for (const auto& g : {std::pair<const char*, const zen::runtime::Generation*>{"prefill", &pre},
                          std::pair<const char*, const zen::runtime::Generation*>{"decode", &dec}}) {
        const zen::runtime::Generation& gen = *g.second;
        const std::uint64_t lfnv =
            fnv1a(gen.last_logits.data(), gen.last_logits.size() * sizeof(float));
        const std::uint64_t tfnv =
            fnv1a(gen.token_ids.data(), gen.token_ids.size() * sizeof(std::uint32_t));
        std::size_t arg = 0;
        for (std::size_t i = 1; i < gen.last_logits.size(); ++i) {
            if (gen.last_logits[i] > gen.last_logits[arg]) arg = i;
        }
        std::printf("[cmp] %-7s logits=%zu fnv=%016llx argmax=%zu first=%.9g last=%.9g | "
                    "tokens=%zu fnv=%016llx\n",
                    g.first, gen.last_logits.size(),
                    static_cast<unsigned long long>(lfnv), arg,
                    gen.last_logits.empty() ? 0.0 : double(gen.last_logits.front()),
                    gen.last_logits.empty() ? 0.0 : double(gen.last_logits.back()),
                    gen.token_ids.size(), static_cast<unsigned long long>(tfnv));
    }
    return 0;
}
