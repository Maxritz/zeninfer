#pragma once
// ZenInfer GGUF expert cache: a slot ring for MoE expert weights plus the
// prefetch predictor that decides what to load next.
//
// Why this exists
// ---------------
// A dense transformer's weights are resident and read in place. A sparse MoE
// model's expert tensors are not: only `used_count` of `expert_count` experts run
// per token per layer, so holding every expert resident wastes most of the
// budget, and reading them straight out of the mmap makes the operating system
// page them back from disk on a schedule nobody controls - a decode step then
// stalls for milliseconds with no accounting of why.
//
// This module puts a bounded, self-describing slab in front of them:
//
//   * a ring of `slots` equally sized slots, each holding one expert's whole
//     block (gate + up + down), sized once from the layer layout;
//   * `acquire()` returns a pinned Lease so the caller can run several GEMMs
//     against the slot without an eviction landing underneath it;
//   * `prefetch()` hands a slot fill to a loader thread, so the copy for the
//     next use overlaps the current layer instead of blocking it;
//   * forecast slots (loaded but not yet used) are evicted before demand slots,
//     and a demand slot is only evicted when nothing cheaper is available.
//
// The predictor is deliberately cheap and pre-attention: MoE routing is sticky
// across adjacent tokens, so the previous token's picks for the same layer are
// the forecast. That needs no extra GEMM, no second model, and is available the
// moment the router has run - one full layer ahead of when the copy is needed.
//
// Determinism: the cache only moves bytes. It never changes operand order, so a
// cached run and an uncached run produce identical bits; the token-id oracles in
// zen_d3d12_flash_parity/zen_generate_ids are the check, run with the cache on
// and off.
//
// Threading: acquire() is safe to call from any thread; the loader is a single
// internal thread. A caller must not hold a Lease across a fork of the cache
// (reset() while a Lease is alive is a programming error and is guarded).

#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>

namespace zen::expert {

// Identifies one expert's weight block: which layer, which expert inside it.
struct Key {
    std::uint32_t layer{};
    std::uint32_t expert{};

    bool operator==(const Key& other) const noexcept {
        return layer == other.layer && expert == other.expert;
    }
};

struct Config {
    // Number of slots in the ring. 0 (or slot_bytes == 0) disables the cache and
    // every call becomes a no-op, so callers can use it unconditionally.
    std::size_t slots{};
    // Bytes per slot: one expert's gate + up + down block. Every layer must fit;
    // the runtime sizes this from its widest MoE layer and skips layers that do
    // not fit rather than letting a fill run off the end of a slot.
    std::size_t slot_bytes{};
    // How many slots the prefetcher may occupy at once. Demand acquires can use
    // them (a forecast slot is ordinary storage until it is either used or
    // evicted), but the loader stops issuing new fills at this count, which is
    // what keeps a speculative fill from displacing a needed expert.
    std::size_t prefetch_slots{};
    // Copy through a loader thread (the reason prefetch is worth anything).
    // false runs fills inline on the calling thread: same bytes, no overlap, and
    // the shape the unit tests use to make ordering deterministic.
    bool threaded{true};
    // Bandwidth cap: bytes the loader may copy between two begin_token() calls.
    // 0 means unlimited. This is Strata's --adapt-mib-per-token and llama.cpp's
    // --moe-expert-cache-inserts ("at most N uploads per layer per step"): every
    // measured implementation finds that unbounded prefetching eats the win,
    // because the copies compete with the compute they were supposed to hide.
    std::size_t bytes_budget_per_token{};
    // Admission gate (Strata's --adapt-min-gain, default 1.5 there): a prefetch is
    // accepted only when the incoming expert's score is at least this multiple of
    // the score of the slot it would displace. 0 disables the gate. Demand
    // acquires bypass it - a miss must be served.
    double admit_gain{};
};

struct Stats {
    std::uint64_t hits{};             // acquire found the expert resident
    std::uint64_t misses{};           // acquire had to fill a slot
    std::uint64_t prefetch_hits{};    // of `hits`, ones the loader had prepared
    std::uint64_t prefetch_issues{};  // fills queued by prefetch()
    std::uint64_t prefetch_drops{};   // fills skipped: already resident or too many forecast slots
    std::uint64_t forecast_evictions{};
    std::uint64_t demand_evictions{};
    std::uint64_t inline_fills{};     // fills run on the calling thread
    std::uint64_t bytes_copied{};
    std::uint64_t no_slot{};          // acquires that found nothing evictable
    std::uint64_t wait_us{};          // time spent waiting for an in-flight prefetch

    // hits / (hits + misses); 0 when nothing was acquired.
    double hit_rate() const noexcept;
    // Fraction of hits that the prefetcher had already placed.
    double prefetch_coverage() const noexcept;
};

namespace detail {
struct CacheImpl;
struct PredictorImpl;
}  // namespace detail

// A pinned slot. While it is alive the cache will not evict that slot, so
// data() stays valid. Releases (unpins) on destruction; movable, not copyable.
class Lease {
public:
    Lease() = default;
    Lease(Lease&& other) noexcept;
    Lease& operator=(Lease&& other) noexcept;
    ~Lease();

    Lease(const Lease&) = delete;
    Lease& operator=(const Lease&) = delete;

    const std::uint8_t* data() const noexcept;
    bool valid() const noexcept { return cache_ != nullptr; }
    void reset() noexcept;

private:
    friend struct detail::CacheImpl;
    Lease(detail::CacheImpl* cache, std::size_t slot) noexcept : cache_(cache), slot_(slot) {}
    detail::CacheImpl* cache_{};
    std::size_t slot_{};
};

// Copies one expert's payload into `dst`, which is exactly `slot_bytes` long.
// Runs on the loader thread for prefetch(), so it may only touch memory the
// caller owns for the cache's lifetime (GGUF mmap, repacked arrays, ...).
using Fill = std::function<void(std::uint8_t* dst)>;

class Cache {
public:
    Cache();
    ~Cache();

    Cache(const Cache&) = delete;
    Cache& operator=(const Cache&) = delete;

    // Allocates the ring and starts the loader. Reconfiguring resets all state.
    // Returns false only on allocation failure or a malformed config.
    bool configure(const Config& config);
    // Stops the loader and frees the ring. Outstanding Leases must be released
    // first; reset() asserts that in debug builds and drops them in release.
    void reset();

    bool enabled() const noexcept;
    std::size_t slot_bytes() const noexcept;
    std::size_t slots() const noexcept;

    // Returns a pinned slot holding `key`, filling it if needed. `fill` runs at
    // most once per miss. `score` is the caller's estimate of how hot this expert
    // is (the predictor's decayed count); it is used only by the admission gate
    // and by eviction ordering. On failure (ring full of pinned slots, or
    // disabled) the returned Lease is invalid and the caller must use its own
    // pointer.
    Lease acquire(const Key& key, const Fill& fill, double score = 1.0);

    // Queues `key` for the loader, which fills a slot ahead of use. A no-op when
    // disabled, already resident, over the forecast budget, over this token's
    // byte budget, rejected by the admission gate, or with no evictable slot.
    void prefetch(const Key& key, const Fill& fill, double score = 1.0);

    // Starts a new token's bandwidth budget and re-ranks forecast slots. The
    // runtime calls it once per decoded token, before the first layer.
    void begin_token();

    Stats stats() const;
    // One-line totals on stderr when `ZEN_EXPERT_CACHE_STATS` is set; the tag
    // names the caller so two runtimes in one process stay distinguishable.
    void report(const char* tag) const;

private:
    std::unique_ptr<detail::CacheImpl> impl_;
};

// Which experts to load before they are asked for.
//
// Two signals, both free:
//   * echo - the same layer's picks on the previous token. Routing is sticky
//     across adjacent tokens, so this is the bulk of a forecast;
//   * heat - a decayed per-(layer, expert) frequency, which covers the first
//     token of a run (no echo yet) and the tail of a layer's forecast when the
//     echo is shorter than the budget.
//
// observe() must be called with the layer's routing decision; forecast() is then
// safe to call from any thread (it reads the snapshot taken by observe()).
class Predictor {
public:
    struct Config {
        std::size_t layers{};
        std::size_t experts{};
        std::size_t used{};
        // Heat decay per token: hot experts stay hot for ~1/(1-decay) tokens.
        double decay{0.85};
        // Weighted in front of heat entries so an echo hit beats a stale hot one.
        bool echo_first{true};
    };

    Predictor();
    ~Predictor();
    Predictor(const Predictor&) = delete;
    Predictor& operator=(const Predictor&) = delete;

    bool configure(const Config& config);
    void reset();

    // Records this layer's picks (the router's top-k, any order) for the current
    // token. Also advances the heat table by one token.
    void observe(std::uint32_t layer, const std::uint32_t* picked, std::size_t count);

    // Writes up to `budget` expert ids for `layer` into `out`, echo first, then
    // hottest-not-already-listed. Returns how many were written.
    std::size_t forecast(std::uint32_t layer, std::uint32_t* out, std::size_t budget) const;

    // Heat only, ignoring the echo: the cold-start and post-prompt fill
    // (Strata refills every free slot after a prompt with the experts it used
    // most; llama.cpp's forks pre-heat from the first prefill the same way).
    std::size_t hot(std::uint32_t layer, std::uint32_t* out, std::size_t budget) const;

    // Decayed count of one expert, the score the admission gate compares. 0 when
    // it has not been routed to recently.
    double score(std::uint32_t layer, std::uint32_t expert) const;

    // Diagnostics: echo length last observed for `layer` (0 if none yet).
    std::size_t echo_size(std::uint32_t layer) const;

private:
    std::unique_ptr<detail::PredictorImpl> impl_;
};

}  // namespace zen::expert
