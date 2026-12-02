// ZenInfer GGUF expert cache - slot ring, asynchronous fills, prefetch predictor.
//
// Design notes and where each decision comes from
// ----------------------------------------------
// The measurements that shaped this file, from implementations that shipped it:
//
//   * Static hot lists do not work. Over a 54k-record mixed workload on a 512-expert
//     model, a top-32 "hot expert" list learned on half the traffic covered ~10% of
//     the other half (uniform is 6.2%). Temporal locality is the real signal: per
//     layer, LRU-64 hits ~67% and LRU-128 ~81% (llama.cpp PR #27861). So this cache
//     is a recency ring, and the predictor is an echo of the previous token's
//     routing, not a popularity table.
//   * Unbounded prefetch eats the win. Every implementation grows a cap: llama.cpp
//     caps inserts per layer per step, Strata caps MiB per token
//     (--adapt-mib-per-token, default 48) and gains per swap (--adapt-min-gain,
//     default 1.5). Hence bytes_budget_per_token and admit_gain here.
//   * Copies must be asynchronous and must never be visible half-written. Strata
//     swaps on a helper thread between verification windows and shows 14-15% on an
//     RTX 4070; llama.cpp publishes new slot mappings only at a sync point. Hence
//     the loader thread plus a pinned Lease instead of a raw pointer.
//   * The cache is for decode. Both projects fall back to the plain path for large
//     batches: llama.cpp only caches batches <= 32 rows, Strata waves the expert
//     GEMMs of a prompt instead. The runtime integration follows that.
//
// Deliberately not here yet (documented in PORT_ANALYSIS/next steps): per-layout
// banks for models whose experts differ in size, swap batching every N tokens,
// wave-partitional prefill, CPU-side execution of misses, and the SSD tier with
// O_DIRECT plus the two-layer router lookahead.

#include "zen/expert_cache.h"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <mutex>
#include <numeric>
#include <thread>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace zen::expert {
namespace {

struct KeyHash {
    std::size_t operator()(const Key& k) const noexcept {
        // layer in the high half, expert in the low: both are small in practice.
        return (static_cast<std::size_t>(k.layer) << 20) ^ static_cast<std::size_t>(k.expert);
    }
};

std::uint64_t now_us() noexcept {
    using clock = std::chrono::steady_clock;
    static const clock::time_point origin = clock::now();
    return static_cast<std::uint64_t>(
        std::chrono::duration_cast<std::chrono::microseconds>(clock::now() - origin).count());
}

bool stats_env() noexcept {
    static const bool on = [] {
        const char* e = std::getenv("ZEN_EXPERT_CACHE_STATS");
        return e && e[0] && e[0] != '0';
    }();
    return on;
}

constexpr std::size_t kNoSlot = static_cast<std::size_t>(-1);
constexpr std::size_t kSlotAlign = 64;

}  // namespace

double Stats::hit_rate() const noexcept {
    const std::uint64_t served = hits + misses;
    return served ? static_cast<double>(hits) / static_cast<double>(served) : 0.0;
}

double Stats::prefetch_coverage() const noexcept {
    return hits ? static_cast<double>(prefetch_hits) / static_cast<double>(hits) : 0.0;
}

// --- Cache -------------------------------------------------------------------

struct detail::CacheImpl {
    struct Slot {
        enum class State : std::uint8_t { empty, loading, resident };
        State state{State::empty};
        // Filled by prefetch() and not used yet: evicted before any demand slot.
        bool forecast{};
        int pins{};
        Key key{};
        std::uint64_t used_at{};
        // The caller's hotness estimate for what is in here, used by admit_gain.
        double score{};
    };

    mutable std::mutex mu;
    std::condition_variable cv_work;   // loader: a job arrived
    std::condition_variable cv_slot;   // acquire: a slot changed state
    Config cfg;
    std::vector<std::uint8_t> ring;
    std::vector<Slot> slots;
    std::unordered_map<Key, std::size_t, KeyHash> index;   // resident key -> slot
    std::unordered_set<Key, KeyHash> queued;               // keys with a live job
    std::uint64_t clock{};
    std::uint64_t bytes_this_token{};
    Stats stats;

    struct Job {
        Key key;
        Fill fill;
        double score{};
    };
    std::deque<Job> jobs;
    std::thread worker;
    bool stop{};

    ~CacheImpl() { shutdown(); }

    bool enabled_locked() const noexcept { return cfg.slots != 0 && cfg.slot_bytes != 0; }

    std::uint8_t* slot_data(std::size_t slot) noexcept {
        return ring.data() + slot * cfg.slot_bytes;
    }

    std::size_t forecast_count_locked() const noexcept {
        std::size_t n = 0;
        for (const Slot& s : slots) {
            if (s.state == Slot::State::resident && s.forecast) ++n;
        }
        return n;
    }

    // Victim order: empty slot, then an unused forecast slot, then (only if a
    // prefetch may displace one) a demand slot.
    //
    // Within a class the victim is the lowest `score` slot, with recency breaking
    // ties - a decayed recency-frequency ranking, not plain LRU. This follows
    // llama.cpp's progression on the same problem: LRU, then a 50/50 split LRU
    // (#30637, +1-5%), then ClassLRU/LRFU with a decaying CRF score (#31233, +6-7%
    // decode and 8% fewer uploads). A pure LRU keeps an expert that had one hit a
    // long time ago ahead of one used steadily since, which is exactly the case
    // that wastes a slot here. `score` is the predictor's decayed count, so the
    // ranking is already computed where the routing is known.
    static bool worse_than(const Slot& a, const Slot& b) noexcept {
        if (a.score != b.score) return a.score < b.score;
        return a.used_at < b.used_at;
    }

    std::size_t find_victim_locked(bool for_prefetch) noexcept {
        for (std::size_t i = 0; i < slots.size(); ++i) {
            if (slots[i].state == Slot::State::empty) return i;
        }
        std::size_t best = kNoSlot;
        for (std::size_t i = 0; i < slots.size(); ++i) {
            const Slot& s = slots[i];
            if (s.state != Slot::State::resident || !s.forecast || s.pins != 0) continue;
            if (best == kNoSlot || worse_than(s, slots[best])) best = i;
        }
        if (best != kNoSlot) return best;
        // A forecast must not displace a demand slot unless the forecast budget
        // says there is room for it; that is what keeps a speculative fill from
        // costing a needed expert.
        if (for_prefetch) {
            const std::size_t cap = cfg.prefetch_slots ? cfg.prefetch_slots : 1;
            if (forecast_count_locked() >= cap) return kNoSlot;
        }
        best = kNoSlot;
        for (std::size_t i = 0; i < slots.size(); ++i) {
            const Slot& s = slots[i];
            if (s.state != Slot::State::resident || s.forecast || s.pins != 0) continue;
            if (best == kNoSlot || worse_than(s, slots[best])) best = i;
        }
        return best;
    }

    void evict_locked(std::size_t slot) noexcept {
        Slot& s = slots[slot];
        if (s.state == Slot::State::resident) {
            index.erase(s.key);
            if (s.forecast) {
                ++stats.forecast_evictions;
            } else {
                ++stats.demand_evictions;
            }
        }
        s = Slot{};
    }

    bool over_budget_locked() const noexcept {
        return cfg.bytes_budget_per_token != 0 &&
               bytes_this_token + cfg.slot_bytes > cfg.bytes_budget_per_token;
    }

    Lease acquire(const Key& key, const Fill& fill, double score) noexcept;
    void prefetch(const Key& key, const Fill& fill, double score) noexcept;
    void unpin(std::size_t slot) noexcept;
    void worker_loop() noexcept;
    void shutdown() noexcept;
};

Lease detail::CacheImpl::acquire(const Key& key, const Fill& fill, double score) noexcept {
    std::unique_lock<std::mutex> lk(mu);
    if (!enabled_locked()) return {};

    std::uint64_t waited = 0;
    for (;;) {
        auto it = index.find(key);
        if (it == index.end()) break;
        Slot& s = slots[it->second];
        if (s.state == Slot::State::resident) {
            ++stats.hits;
            if (s.forecast) {
                ++stats.prefetch_hits;
                s.forecast = false;
            }
            ++s.pins;
            s.used_at = ++clock;
            s.score = score;
            return Lease(this, it->second);
        }
        // A prefetch is filling this exact expert: wait for it instead of copying
        // the same bytes twice.
        const std::uint64_t t0 = now_us();
        cv_slot.wait(lk);
        waited += now_us() - t0;
        if (stop) return {};
    }

    ++stats.misses;
    const std::size_t slot = find_victim_locked(false);
    if (slot == kNoSlot) {
        ++stats.no_slot;
        stats.wait_us += waited;
        return {};
    }
    evict_locked(slot);
    {
        Slot& s = slots[slot];
        s.state = Slot::State::loading;
        s.key = key;
        s.pins = 1;   // held across the fill so nothing evicts it
        s.score = score;
        index[key] = slot;
    }
    std::uint8_t* dst = slot_data(slot);
    lk.unlock();
    if (fill) fill(dst);
    lk.lock();

    // reset() cannot run concurrently with a Lease by contract, but a shutdown
    // during teardown can; leave the slot alone in that case.
    if (slot >= slots.size() || slots[slot].state != Slot::State::loading ||
        !(slots[slot].key == key)) {
        return {};
    }
    Slot& s = slots[slot];
    s.state = Slot::State::resident;
    s.forecast = false;
    --s.pins;   // drop the load pin
    ++s.pins;   // pin for the caller
    s.used_at = ++clock;
    ++stats.inline_fills;
    stats.bytes_copied += cfg.slot_bytes;
    bytes_this_token += cfg.slot_bytes;
    stats.wait_us += waited;
    cv_slot.notify_all();
    return Lease(this, slot);
}

void detail::CacheImpl::prefetch(const Key& key, const Fill& fill, double score) noexcept {
    if (!fill) return;
    // unique_lock: the inline (unthreaded) path below releases it around the copy
    // so a concurrent acquire for another key is not held up by the memcpy.
    std::unique_lock<std::mutex> lk(mu);
    if (!enabled_locked()) return;
    if (index.count(key) != 0 || queued.count(key) != 0) {
        ++stats.prefetch_drops;
        return;
    }
    const std::size_t cap = cfg.prefetch_slots ? cfg.prefetch_slots : 1;
    if (forecast_count_locked() + queued.size() >= cap) {
        ++stats.prefetch_drops;
        return;
    }
    if (over_budget_locked()) {
        ++stats.prefetch_drops;
        return;
    }
    if (cfg.admit_gain > 0.0) {
        const std::size_t victim = find_victim_locked(true);
        if (victim == kNoSlot) {
            ++stats.prefetch_drops;
            return;
        }
        const Slot& v = slots[victim];
        if (v.state == Slot::State::resident) {
            // Strata's --adapt-min-gain: pay for the swap only when the expert
            // coming in is clearly hotter than the one going out.
            if (v.score > 0.0 && score < cfg.admit_gain * v.score) {
                ++stats.prefetch_drops;
                return;
            }
        }
    }
    ++stats.prefetch_issues;
    queued.insert(key);
    Job job;
    job.key = key;
    job.fill = fill;
    job.score = score;
    if (cfg.threaded && worker.joinable()) {
        jobs.push_back(std::move(job));
        cv_work.notify_one();
        return;
    }
    // Inline fill: the deterministic shape the unit tests use.
    const std::size_t slot = find_victim_locked(true);
    if (slot == kNoSlot) {
        queued.erase(key);
        ++stats.no_slot;
        return;
    }
    evict_locked(slot);
    {
        Slot& s = slots[slot];
        s.state = Slot::State::loading;
        s.key = key;
        s.pins = 1;
        s.forecast = true;
        s.score = score;
        index[key] = slot;
    }
    std::uint8_t* dst = slot_data(slot);
    lk.unlock();
    fill(dst);
    lk.lock();
    if (slot < slots.size() && slots[slot].state == Slot::State::loading) {
        slots[slot].state = Slot::State::resident;
        slots[slot].pins = 0;
        stats.bytes_copied += cfg.slot_bytes;
        bytes_this_token += cfg.slot_bytes;
        cv_slot.notify_all();
    }
    queued.erase(key);
}

void detail::CacheImpl::unpin(std::size_t slot) noexcept {
    std::lock_guard<std::mutex> lk(mu);
    if (slot < slots.size() && slots[slot].pins > 0) --slots[slot].pins;
    cv_slot.notify_all();
}

void detail::CacheImpl::worker_loop() noexcept {
    for (;;) {
        Job job;
        {
            std::unique_lock<std::mutex> lk(mu);
            cv_work.wait(lk, [this] { return stop || !jobs.empty(); });
            if (jobs.empty()) {
                if (stop) return;
                continue;
            }
            job = std::move(jobs.front());
            jobs.pop_front();
        }

        std::unique_lock<std::mutex> lk(mu);
        if (stop) return;
        if (over_budget_locked()) {
            queued.erase(job.key);
            ++stats.prefetch_drops;
            continue;
        }
        const std::size_t slot = find_victim_locked(true);
        if (slot == kNoSlot) {
            queued.erase(job.key);
            ++stats.no_slot;
            continue;
        }
        evict_locked(slot);
        {
            Slot& s = slots[slot];
            s.state = Slot::State::loading;
            s.key = job.key;
            s.pins = 1;
            s.forecast = true;
            s.score = job.score;
            index[job.key] = slot;
        }
        std::uint8_t* dst = slot_data(slot);
        lk.unlock();
        job.fill(dst);
        lk.lock();
        if (!stop && slot < slots.size() && slots[slot].state == Slot::State::loading) {
            slots[slot].state = Slot::State::resident;
            slots[slot].pins = 0;
            stats.bytes_copied += cfg.slot_bytes;
            bytes_this_token += cfg.slot_bytes;
        }
        queued.erase(job.key);
        cv_slot.notify_all();
    }
}

void detail::CacheImpl::shutdown() noexcept {
    {
        std::lock_guard<std::mutex> lk(mu);
        stop = true;
        jobs.clear();
        queued.clear();
    }
    cv_work.notify_all();
    if (worker.joinable()) worker.join();
    std::lock_guard<std::mutex> lk(mu);
    index.clear();
    slots.clear();
    ring.clear();
    cfg = Config{};
    bytes_this_token = 0;
    stop = false;
}

// --- Lease -------------------------------------------------------------------

Lease::Lease(Lease&& other) noexcept : cache_(other.cache_), slot_(other.slot_) {
    other.cache_ = nullptr;
    other.slot_ = 0;
}

Lease& Lease::operator=(Lease&& other) noexcept {
    if (this != &other) {
        reset();
        cache_ = other.cache_;
        slot_ = other.slot_;
        other.cache_ = nullptr;
        other.slot_ = 0;
    }
    return *this;
}

Lease::~Lease() { reset(); }

const std::uint8_t* Lease::data() const noexcept {
    if (!cache_) return nullptr;
    return cache_->slot_data(slot_);
}

void Lease::reset() noexcept {
    if (!cache_) return;
    cache_->unpin(slot_);
    cache_ = nullptr;
    slot_ = 0;
}

// --- Cache -------------------------------------------------------------------

Cache::Cache() : impl_(std::make_unique<detail::CacheImpl>()) {}
Cache::~Cache() = default;

bool Cache::configure(const Config& config) {
    reset();
    if (config.slots == 0 || config.slot_bytes == 0) return true;   // disabled, not an error
    Config cfg = config;
    // 64-byte slots: every kernel here reads 16-byte blocks, and an unaligned ring
    // would turn one vector load into two.
    cfg.slot_bytes = (cfg.slot_bytes + kSlotAlign - 1) / kSlotAlign * kSlotAlign;
    std::vector<std::uint8_t> ring;
    try {
        ring.assign(cfg.slots * cfg.slot_bytes, 0);
    } catch (...) {
        return false;
    }
    std::lock_guard<std::mutex> lk(impl_->mu);
    impl_->cfg = cfg;
    impl_->ring = std::move(ring);
    impl_->slots.assign(cfg.slots, detail::CacheImpl::Slot{});
    impl_->index.clear();
    impl_->queued.clear();
    impl_->jobs.clear();
    impl_->clock = 0;
    impl_->bytes_this_token = 0;
    impl_->stats = Stats{};
    impl_->stop = false;
    if (cfg.threaded) impl_->worker = std::thread([this] { impl_->worker_loop(); });
    return true;
}

void Cache::reset() {
    if (!impl_) return;
    impl_->shutdown();
    std::lock_guard<std::mutex> lk(impl_->mu);
    impl_->stats = Stats{};
}

bool Cache::enabled() const noexcept {
    std::lock_guard<std::mutex> lk(impl_->mu);
    return impl_->enabled_locked();
}

std::size_t Cache::slot_bytes() const noexcept {
    std::lock_guard<std::mutex> lk(impl_->mu);
    return impl_->cfg.slot_bytes;
}

std::size_t Cache::slots() const noexcept {
    std::lock_guard<std::mutex> lk(impl_->mu);
    return impl_->cfg.slots;
}

Lease Cache::acquire(const Key& key, const Fill& fill, double score) {
    return impl_->acquire(key, fill, score);
}

void Cache::prefetch(const Key& key, const Fill& fill, double score) {
    impl_->prefetch(key, fill, score);
}

void Cache::begin_token() {
    std::lock_guard<std::mutex> lk(impl_->mu);
    impl_->bytes_this_token = 0;
}

Stats Cache::stats() const {
    std::lock_guard<std::mutex> lk(impl_->mu);
    return impl_->stats;
}

void Cache::report(const char* tag) const {
    if (!stats_env()) return;
    const Stats s = stats();
    std::fprintf(stderr,
                 "[expert-cache] %s slots=%zu slot_kb=%.1f hit_rate=%.1f%% prefetch_cov=%.1f%% "
                 "hits=%llu misses=%llu issued=%llu dropped=%llu evict_forecast=%llu "
                 "evict_demand=%llu inline=%llu no_slot=%llu bytes_mb=%.1f wait_ms=%.1f\n",
                 tag ? tag : "?",
                 static_cast<std::size_t>(slots()),
                 static_cast<double>(slot_bytes()) / 1024.0,
                 100.0 * s.hit_rate(),
                 100.0 * s.prefetch_coverage(),
                 static_cast<unsigned long long>(s.hits),
                 static_cast<unsigned long long>(s.misses),
                 static_cast<unsigned long long>(s.prefetch_issues),
                 static_cast<unsigned long long>(s.prefetch_drops),
                 static_cast<unsigned long long>(s.forecast_evictions),
                 static_cast<unsigned long long>(s.demand_evictions),
                 static_cast<unsigned long long>(s.inline_fills),
                 static_cast<unsigned long long>(s.no_slot),
                 static_cast<double>(s.bytes_copied) / (1024.0 * 1024.0),
                 static_cast<double>(s.wait_us) / 1000.0);
    std::fflush(stderr);
}

// --- Predictor ---------------------------------------------------------------

struct detail::PredictorImpl {
    Predictor::Config cfg;
    // The previous token's picks for each layer: the forecast while they exist.
    std::vector<std::vector<std::uint32_t>> echo;
    // Decayed routing counts, one row per layer.
    std::vector<double> heat;
    mutable std::mutex mu;

    std::size_t hot_locked(std::uint32_t layer, std::uint32_t* out, std::size_t budget) const {
        if (layer >= cfg.layers || !out || budget == 0) return 0;
        const double* row = heat.data() + static_cast<std::size_t>(layer) * cfg.experts;
        std::vector<std::uint32_t> idx(cfg.experts);
        std::iota(idx.begin(), idx.end(), 0u);
        const std::size_t want = std::min(budget, cfg.experts);
        std::partial_sort(idx.begin(), idx.begin() + want, idx.end(),
                          [row](std::uint32_t a, std::uint32_t b) { return row[a] > row[b]; });
        std::size_t n = 0;
        for (std::size_t i = 0; i < want; ++i) {
            if (row[idx[i]] <= 0.0) break;
            out[n++] = idx[i];
        }
        return n;
    }
};

Predictor::Predictor() : impl_(std::make_unique<detail::PredictorImpl>()) {}
Predictor::~Predictor() = default;

bool Predictor::configure(const Predictor::Config& config) {
    if (config.layers == 0 || config.experts == 0) {
        if (impl_) impl_->cfg = Predictor::Config{};
        return true;
    }
    Predictor::Config cfg = config;
    if (cfg.used == 0) cfg.used = 1;
    if (cfg.used > cfg.experts) cfg.used = cfg.experts;
    if (!(cfg.decay > 0.0 && cfg.decay <= 1.0)) cfg.decay = 0.85;
    try {
        std::lock_guard<std::mutex> lk(impl_->mu);
        impl_->cfg = cfg;
        impl_->echo.assign(cfg.layers, {});
        impl_->heat.assign(static_cast<std::size_t>(cfg.layers) * cfg.experts, 0.0);
        return true;
    } catch (...) {
        return false;
    }
}

void Predictor::reset() {
    if (!impl_) return;
    std::lock_guard<std::mutex> lk(impl_->mu);
    for (auto& e : impl_->echo) e.clear();
    std::fill(impl_->heat.begin(), impl_->heat.end(), 0.0);
}

void Predictor::observe(std::uint32_t layer, const std::uint32_t* picked, std::size_t count) {
    if (!impl_ || !picked || count == 0) return;
    std::lock_guard<std::mutex> lk(impl_->mu);
    const Predictor::Config& cfg = impl_->cfg;
    if (layer >= cfg.layers) return;
    // One decay step per token: a layer is observed exactly once per token.
    double* row = impl_->heat.data() + static_cast<std::size_t>(layer) * cfg.experts;
    for (std::size_t e = 0; e < cfg.experts; ++e) row[e] *= cfg.decay;
    std::vector<std::uint32_t> now;
    now.reserve(count);
    for (std::size_t i = 0; i < count; ++i) {
        const std::uint32_t e = picked[i];
        if (e >= cfg.experts) continue;
        row[e] += 1.0;
        now.push_back(e);
    }
    impl_->echo[layer] = std::move(now);
}

std::size_t Predictor::forecast(std::uint32_t layer, std::uint32_t* out,
                                std::size_t budget) const {
    if (!impl_ || !out || budget == 0) return 0;
    std::lock_guard<std::mutex> lk(impl_->mu);
    if (layer >= impl_->cfg.layers) return 0;
    const auto& echo = impl_->echo[layer];
    if (!echo.empty()) {
        // Echo first: the previous token's routing is the cheap, pre-attention
        // prediction, and the measurement above says recency is what pays.
        const std::size_t n = std::min(budget, echo.size());
        std::copy_n(echo.begin(), n, out);
        return n;
    }
    return impl_->hot_locked(layer, out, budget);
}

std::size_t Predictor::hot(std::uint32_t layer, std::uint32_t* out, std::size_t budget) const {
    if (!impl_) return 0;
    std::lock_guard<std::mutex> lk(impl_->mu);
    return impl_->hot_locked(layer, out, budget);
}

double Predictor::score(std::uint32_t layer, std::uint32_t expert) const {
    if (!impl_) return 0.0;
    std::lock_guard<std::mutex> lk(impl_->mu);
    const Predictor::Config& cfg = impl_->cfg;
    if (layer >= cfg.layers || expert >= cfg.experts) return 0.0;
    return impl_->heat[static_cast<std::size_t>(layer) * cfg.experts + expert];
}

std::size_t Predictor::echo_size(std::uint32_t layer) const {
    if (!impl_) return 0;
    std::lock_guard<std::mutex> lk(impl_->mu);
    if (layer >= impl_->cfg.layers) return 0;
    return impl_->echo[layer].size();
}

}  // namespace zen::expert
