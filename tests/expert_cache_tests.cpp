// Unit tests for zen::expert: the slot ring, its loader, and the prefetch
// predictor.
//
// These are behavioural, not performance tests: they pin the invariants the
// runtime depends on (a pinned slot is never reused, a forecast never displaces a
// needed expert, the byte budget is per token, the admission gate holds) and the
// predictor's echo/heat behaviour. The end-to-end check that the cache does not
// change model output is the Tiny-Moe token-id comparison in the verification
// notes: this file cannot see a model.

#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <random>
#include <string>
#include <thread>
#include <vector>

#include "zen/expert_cache.h"

namespace {

int g_failures = 0;

void check(bool ok, const std::string& what) {
    std::printf("%s %s\n", ok ? "  ok  " : " FAIL ", what.c_str());
    if (!ok) ++g_failures;
}

// A payload generator that writes a recognisable pattern: byte i of key k is
// (k * 31 + i) & 0xff. Lets a test prove which expert landed in a slot.
zen::expert::Fill make_fill(std::uint32_t layer, std::uint32_t expert, std::size_t bytes) {
    return [layer, expert, bytes](std::uint8_t* dst) {
        for (std::size_t i = 0; i < bytes; ++i)
            dst[i] = static_cast<std::uint8_t>((layer * 31u + expert * 7u + i) & 0xffu);
    };
}

bool pattern_ok(const std::uint8_t* data, std::uint32_t layer, std::uint32_t expert,
                std::size_t bytes) {
    if (!data) return false;
    for (std::size_t i = 0; i < bytes; ++i) {
        const std::uint8_t want = static_cast<std::uint8_t>((layer * 31u + expert * 7u + i) & 0xffu);
        if (data[i] != want) return false;
    }
    return true;
}

void test_disabled() {
    zen::expert::Cache cache;   // never configured
    zen::expert::Key k{0, 0};
    auto lease = cache.acquire(k, make_fill(0, 0, 64));
    check(!lease.valid(), "disabled cache: acquire returns an invalid lease");
    cache.prefetch(k, make_fill(0, 0, 64));
    const auto s = cache.stats();
    check(s.hits == 0 && s.misses == 0 && s.prefetch_issues == 0,
          "disabled cache: no work is recorded");
}

void test_basic_and_hits() {
    zen::expert::Cache cache;
    zen::expert::Config cfg;
    cfg.slots = 4;
    cfg.slot_bytes = 64;
    cfg.threaded = false;
    check(cache.configure(cfg), "configure 4 slots");

    for (std::uint32_t e = 0; e < 4; ++e) {
        auto lease = cache.acquire({0, e}, make_fill(0, e, 64));
        check(lease.valid() && pattern_ok(lease.data(), 0, e, 64),
              "acquire miss fills the slot with that expert");
    }
    auto s = cache.stats();
    check(s.misses == 4 && s.hits == 0, "four distinct experts are four misses");

    auto again = cache.acquire({0, 2}, make_fill(0, 2, 64));
    check(again.valid() && pattern_ok(again.data(), 0, 2, 64), "re-acquire keeps the payload");
    s = cache.stats();
    check(s.hits == 1 && s.misses == 4, "re-acquire is a hit");
    check(s.demand_evictions == 0, "nothing was evicted while slots remained");
}

void test_eviction_by_score() {
    zen::expert::Cache cache;
    zen::expert::Config cfg;
    cfg.slots = 3;
    cfg.slot_bytes = 32;
    cfg.threaded = false;
    cache.configure(cfg);

    // Scores 5 / 2 / 1: the cold expert is the one to go.
    for (std::uint32_t e = 0; e < 3; ++e) {
        const double score = e == 0 ? 5.0 : (e == 1 ? 2.0 : 1.0);
        auto lease = cache.acquire({0, e}, make_fill(0, e, 32), score);
        check(lease.valid(), "fill scored slot");
    }
    auto lease = cache.acquire({0, 9}, make_fill(0, 9, 32), 4.0);
    check(lease.valid() && pattern_ok(lease.data(), 0, 9, 32), "the newcomer landed");
    auto s = cache.stats();
    check(s.demand_evictions == 1, "exactly one demand eviction");
    // The lowest-scored expert (id 2) is the one that went; 0, 1 and 9 stayed.
    auto evicted = cache.acquire({0, 2}, make_fill(0, 2, 32), 1.0);
    check(evicted.valid() && cache.stats().misses == 5, "the cold expert was the evicted one");
    const auto h = cache.acquire({0, 0}, make_fill(0, 0, 32), 5.0);
    check(h.valid() && pattern_ok(h.data(), 0, 0, 32), "the hottest expert survived");
}

void test_pinned_slots_stay() {
    zen::expert::Cache cache;
    zen::expert::Config cfg;
    cfg.slots = 2;
    cfg.slot_bytes = 16;
    cfg.threaded = false;
    cache.configure(cfg);

    auto a = cache.acquire({0, 0}, make_fill(0, 0, 16));
    {
        auto b = cache.acquire({0, 1}, make_fill(0, 1, 16));
        check(a.valid() && b.valid(), "both slots pinned");
        auto c = cache.acquire({0, 2}, make_fill(0, 2, 16));
        check(!c.valid(), "a full ring of pinned slots refuses a new expert");
        check(pattern_ok(a.data(), 0, 0, 16), "the pinned payload was not disturbed");
    }
    // b is released: the slot can be reused now.
    auto d = cache.acquire({0, 2}, make_fill(0, 2, 16));
    check(d.valid() && pattern_ok(d.data(), 0, 2, 16), "released slot takes a new expert");
    check(pattern_ok(a.data(), 0, 0, 16), "the still-pinned payload is intact");
    check(cache.stats().no_slot == 1, "the refusal was counted");
}

void test_lease_move() {
    zen::expert::Cache cache;
    zen::expert::Config cfg;
    cfg.slots = 1;
    cfg.slot_bytes = 16;
    cfg.threaded = false;
    cache.configure(cfg);

    auto a = cache.acquire({0, 0}, make_fill(0, 0, 16));
    check(a.valid(), "lease acquired");
    zen::expert::Lease moved = std::move(a);
    check(moved.valid() && !a.valid(), "move transfers ownership");
    check(pattern_ok(moved.data(), 0, 0, 16), "moved lease still points at the payload");
    auto blocked = cache.acquire({0, 1}, make_fill(0, 1, 16));
    check(!blocked.valid(), "the moved lease still pins its slot");
    moved.reset();
    auto ok = cache.acquire({0, 1}, make_fill(0, 1, 16));
    check(ok.valid(), "after reset the slot is evictable");
}

void test_prefetch_inline() {
    zen::expert::Cache cache;
    zen::expert::Config cfg;
    cfg.slots = 4;
    cfg.slot_bytes = 32;
    cfg.prefetch_slots = 2;
    cfg.threaded = false;
    cache.configure(cfg);

    cache.prefetch({0, 7}, make_fill(0, 7, 32), 1.0);
    auto s = cache.stats();
    check(s.prefetch_issues == 1, "prefetch issued");
    auto lease = cache.acquire({0, 7}, make_fill(0, 7, 32), 1.0);
    check(lease.valid() && pattern_ok(lease.data(), 0, 7, 32), "prefetched payload is correct");
    s = cache.stats();
    check(s.hits == 1 && s.prefetch_hits == 1, "the acquire was a prefetch hit");
    check(s.misses == 0, "no demand copy was needed");
}

void test_prefetch_budget() {
    zen::expert::Cache cache;
    zen::expert::Config cfg;
    cfg.slots = 8;
    cfg.slot_bytes = 64;   // configure() rounds to 64, so size the budget from that
    cfg.prefetch_slots = 8;
    cfg.threaded = false;
    cfg.bytes_budget_per_token = 64;   // exactly one slot per token
    cache.configure(cfg);

    cache.prefetch({0, 0}, make_fill(0, 0, 64), 1.0);
    cache.prefetch({0, 1}, make_fill(0, 1, 64), 1.0);
    auto s = cache.stats();
    check(s.prefetch_issues == 1 && s.prefetch_drops == 1,
          "the per-token byte budget stops the second fill");

    cache.begin_token();
    cache.prefetch({0, 1}, make_fill(0, 1, 64), 1.0);
    s = cache.stats();
    check(s.prefetch_issues == 2, "a new token reopens the budget");
}

void test_forecast_budget_and_eviction() {
    zen::expert::Cache cache;
    zen::expert::Config cfg;
    cfg.slots = 2;
    cfg.slot_bytes = 16;
    cfg.prefetch_slots = 2;
    cfg.threaded = false;
    cache.configure(cfg);

    cache.prefetch({0, 0}, make_fill(0, 0, 16), 1.0);
    cache.prefetch({0, 1}, make_fill(0, 1, 16), 1.0);
    cache.prefetch({0, 2}, make_fill(0, 2, 16), 1.0);
    auto s = cache.stats();
    check(s.prefetch_issues == 2 && s.prefetch_drops == 1,
          "the forecast budget caps speculative fills");

    // A demand miss must take a forecast slot rather than fail.
    auto lease = cache.acquire({0, 5}, make_fill(0, 5, 16), 1.0);
    check(lease.valid() && pattern_ok(lease.data(), 0, 5, 16), "demand displaces a forecast");
    s = cache.stats();
    check(s.forecast_evictions == 1, "the displaced forecast was counted as such");
}

void test_admission_gate() {
    zen::expert::Cache cache;
    zen::expert::Config cfg;
    cfg.slots = 2;
    cfg.slot_bytes = 16;
    cfg.prefetch_slots = 2;
    cfg.threaded = false;
    cfg.admit_gain = 2.0;
    cache.configure(cfg);

    {
        auto held = cache.acquire({0, 0}, make_fill(0, 0, 16), 4.0);
        auto held2 = cache.acquire({0, 5}, make_fill(0, 5, 16), 4.0);
        check(held.valid() && held2.valid(), "both slots hold hot experts");
    }   // released: resident, and now evictable
    // Both evictable candidates score 4.0, so an incoming 1.0 cannot pay for a
    // swap (an empty slot would have been used, which is why both are filled).
    cache.prefetch({0, 1}, make_fill(0, 1, 16), 1.0);
    auto s = cache.stats();
    check(s.prefetch_drops == 1 && s.prefetch_issues == 0,
          "admission gate rejects a colder incoming expert");
    // Twice as hot as the incumbent is enough.
    cache.prefetch({0, 2}, make_fill(0, 2, 16), 9.0);
    s = cache.stats();
    check(s.prefetch_issues == 1, "admission gate accepts a clearly hotter expert");
}

void test_threaded_prefetch() {
    zen::expert::Cache cache;
    zen::expert::Config cfg;
    cfg.slots = 4;
    cfg.slot_bytes = 1024;
    cfg.prefetch_slots = 4;
    cfg.threaded = true;
    check(cache.configure(cfg), "configure threaded cache");

    constexpr std::size_t kExperts = 4;
    for (std::uint32_t e = 0; e < kExperts; ++e) {
        cache.prefetch({0, e}, make_fill(0, e, 1024), 1.0);
    }
    // The loader is asynchronous: wait for it to place all four.
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(5);
    for (;;) {
        const auto s = cache.stats();
        if (s.bytes_copied >= kExperts * 1024u) break;
        if (std::chrono::steady_clock::now() > deadline) break;
        std::this_thread::sleep_for(std::chrono::milliseconds(2));
    }
    std::uint32_t prefetch_hits = 0;
    for (std::uint32_t e = 0; e < kExperts; ++e) {
        auto lease = cache.acquire({0, e}, make_fill(0, e, 1024), 1.0);
        if (!lease.valid() || !pattern_ok(lease.data(), 0, e, 1024)) {
            check(false, "threaded prefetch payload mismatch");
            return;
        }
        if (cache.stats().prefetch_hits > prefetch_hits) ++prefetch_hits;
    }
    check(prefetch_hits == kExperts, "every threaded prefetch was a hit");
    check(cache.stats().misses == 0, "no demand copy after the loader ran");
}

void test_concurrent_acquire() {
    zen::expert::Cache cache;
    zen::expert::Config cfg;
    cfg.slots = 16;
    cfg.slot_bytes = 128;
    cfg.prefetch_slots = 4;
    cfg.threaded = true;
    cache.configure(cfg);

    std::atomic<bool> bad{false};
    std::vector<std::thread> threads;
    for (int t = 0; t < 4; ++t) {
        threads.emplace_back([&cache, &bad, t] {
            std::mt19937 rng(1234u + std::uint32_t(t));
            std::uniform_int_distribution<std::uint32_t> pick(0, 23);
            for (int i = 0; i < 200; ++i) {
                const std::uint32_t e = pick(rng);
                auto lease = cache.acquire({0, e}, make_fill(0, e, 128), 1.0);
                if (lease.valid() && !pattern_ok(lease.data(), 0, e, 128)) bad = true;
                if (i % 7 == 0) cache.prefetch({0, (e + 1) % 24}, make_fill(0, (e + 1) % 24, 128), 1.0);
            }
        });
    }
    for (auto& th : threads) th.join();
    check(!bad, "every payload read under concurrency was intact");
    const auto s = cache.stats();
    check(s.hits + s.misses == 800, "every acquire was accounted for");
}

void test_predictor() {
    zen::expert::Predictor pred;
    zen::expert::Predictor::Config cfg;
    cfg.layers = 2;
    cfg.experts = 8;
    cfg.used = 2;
    cfg.decay = 0.5;
    check(pred.configure(cfg), "configure predictor");

    const std::uint32_t first[2] = {1, 3};
    pred.observe(0, first, 2);
    check(pred.echo_size(0) == 2, "echo records the routing");

    std::uint32_t out[4] = {};
    std::size_t n = pred.forecast(0, out, 4);
    check(n == 2 && out[0] == 1 && out[1] == 3, "forecast echoes the previous token");
    check(pred.forecast(1, out, 4) == 0,
          "a layer with no routing and no heat predicts nothing");

    // A new token: the echo is replaced and the old counts decay.
    const std::uint32_t second[2] = {2, 5};
    pred.observe(0, second, 2);
    n = pred.forecast(0, out, 4);
    check(n == 2 && out[0] == 2 && out[1] == 5, "forecast follows the newest routing");
    check(pred.score(0, 1) < 0.9 && pred.score(0, 1) > 0.1, "old expert decayed but is present");
    check(pred.score(0, 2) == 1.0, "new expert scored once");

    // Hot list ignores the echo: the cold-start fill.
    n = pred.hot(0, out, 4);
    check(n == 4, "hot() lists every expert with a non-zero count");
    check(out[0] == 2 || out[0] == 5, "the newest experts rank first");

    pred.reset();
    check(pred.echo_size(0) == 0 && pred.score(0, 2) == 0.0, "reset clears the predictor");
}

}  // namespace

int main() {
    std::printf("expert cache tests\n");
    test_disabled();
    test_basic_and_hits();
    test_eviction_by_score();
    test_pinned_slots_stay();
    test_lease_move();
    test_prefetch_inline();
    test_prefetch_budget();
    test_forecast_budget_and_eviction();
    test_admission_gate();
    test_threaded_prefetch();
    test_concurrent_acquire();
    test_predictor();

    if (g_failures) {
        std::printf("FAILED %d check(s)\n", g_failures);
        return 1;
    }
    std::printf("PASS\n");
    return 0;
}
