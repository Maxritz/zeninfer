// ZenInfer Direct3D 12 backend - rope, KV cache, attention and the fused
// decode/prefill chains.
//
// Every fused entry point here fills ONE command list and waits on ONE fence for
// the whole chain. That is the structural difference from the previous backend,
// which paid a submit-and-wait per operator; on an Intel iGPU a queue round trip
// costs far more than the dispatch it wraps.
#include "dx_backend_impl.h"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <vector>

namespace zen::d3d12::impl {
namespace {

// Device-side helpers. They record into the open list; the caller decides when to
// flush and what to read back.
bool rms_dev(State& s, View x, View weight, View y, std::size_t rows,
             std::size_t columns, float epsilon) {
    Params p;
    p.set_u32(0, static_cast<std::uint32_t>(rows));
    p.set_u32(1, static_cast<std::uint32_t>(columns));
    p.set_f32(4, epsilon);
    return run(s, pso_rmsnorm(), p, static_cast<unsigned>(rows), 1, 1,
               {x, weight}, {y});
}

bool add_dev(State& s, View a, View b, View out, std::size_t count) {
    Params p;
    p.set_u32(0, static_cast<std::uint32_t>(count));
    const unsigned gx = std::min<unsigned>(65535u, static_cast<unsigned>((count + 255) / 256));
    return run(s, pso_addn(), p, gx, 1, 1, {a, b}, {out});
}

bool silu_dev(State& s, View gate, View up, View out, std::size_t count) {
    Params p;
    p.set_u32(0, static_cast<std::uint32_t>(count));
    const unsigned gx = std::min<unsigned>(65535u, static_cast<unsigned>((count + 255) / 256));
    return run(s, pso_silu_mul(), p, gx, 1, 1, {gate, up}, {out});
}

bool gemm_dev(State& s, Weight* w, View x, std::size_t x_base_off, View y, std::size_t tokens,
              std::size_t rows) {
    Params p;
    p.set_u32(0, static_cast<std::uint32_t>(rows));
    p.set_u32(1, w->blocks_per_row);
    p.set_u32(2, static_cast<std::uint32_t>(tokens));
    View xin = x;
    xin.offset += x_base_off;
    ID3D12PipelineState* pso = (tokens == 1) ? pso_matvec_q8() : pso_matmul_q8();
    if (!pso) return false;
    const unsigned gx = static_cast<unsigned>((rows + 7) / 8);
    const unsigned gy = (tokens == 1) ? 1u : static_cast<unsigned>((tokens + 7) / 8);
    return run(s, pso, p, gx, gy, 1,
               {{&w->buf, 0}, {&w->buf, w->scale_offset}, xin}, {y});
}

bool rope_dev(State& s, View x, View cos_t, View sin_t, View out, std::size_t tokens,
              std::size_t heads, std::size_t head_dim, std::size_t pairs, bool interleaved) {
    Params p;
    p.set_u32(0, static_cast<std::uint32_t>(tokens));
    p.set_u32(1, static_cast<std::uint32_t>(heads));
    p.set_u32(2, static_cast<std::uint32_t>(head_dim));
    p.set_u32(3, static_cast<std::uint32_t>(pairs));
    p.set_u32(4, interleaved ? 1u : 0u);
    p.set_u32(5, static_cast<std::uint32_t>(pairs));
    const std::uint64_t total = tokens * heads * head_dim;
    const unsigned gx = std::min<unsigned>(65535u,
                                           static_cast<unsigned>((total + 255) / 256));
    return run(s, pso_rope(), p, gx, 1, 1, {x, cos_t, sin_t}, {out});
}

// One attention dispatch. `first_query_pos` is the absolute position of the first
// row of q, so decode (tokens = 1) and prefill use the same kernel.
bool attention_dev(State& s, View q, View k_layer, View v_layer, View out, std::size_t tokens,
                   std::size_t first_query_pos, std::size_t first_pos, std::size_t heads,
                   std::size_t kv_heads, std::size_t head_dim, std::size_t context,
                   float inv_scale) {
    Params p;
    p.set_u32(0, static_cast<std::uint32_t>(heads));
    p.set_u32(1, static_cast<std::uint32_t>(kv_heads));
    p.set_u32(2, static_cast<std::uint32_t>(head_dim));
    p.set_u32(3, static_cast<std::uint32_t>(first_query_pos));
    p.set_u32(4, static_cast<std::uint32_t>(first_pos));
    p.set_f32(5, inv_scale);
    p.set_u32(6, static_cast<std::uint32_t>(context));
    p.set_u32(7, static_cast<std::uint32_t>(heads / std::max<std::size_t>(kv_heads, 1)));
    ID3D12PipelineState* pso = pso_attention();
    if (!pso) return false;
    return run(s, pso, p, static_cast<unsigned>(heads), static_cast<unsigned>(tokens), 1,
               {q, k_layer, v_layer}, {out});
}

bool kv_store_dev(State& s, View k_src, View v_src, View k_dst, View v_dst,
                  std::size_t kv_heads, std::size_t head_dim, std::size_t context,
                  std::size_t pos) {
    Params p;
    p.set_u32(0, static_cast<std::uint32_t>(kv_heads));
    p.set_u32(1, static_cast<std::uint32_t>(head_dim));
    p.set_u32(2, static_cast<std::uint32_t>(context));
    p.set_u32(3, static_cast<std::uint32_t>(pos));
    const std::uint64_t total = kv_heads * head_dim;
    const unsigned gx = std::min<unsigned>(65535u, static_cast<unsigned>((total + 255) / 256));
    return run(s, pso_kv_store(), p, gx, 1, 1, {k_src, v_src}, {k_dst, v_dst});
}

struct ScratchMark {
    std::uint64_t bytes{};
};

std::uint64_t take(ScratchMark& m, std::uint64_t bytes) {
    const std::uint64_t at = m.bytes;
    m.bytes = dx::align_up(m.bytes + bytes, 256);
    return at;
}

std::uint64_t kv_stride(const State& s) {
    return static_cast<std::uint64_t>(s.kv_heads) * s.kv_context * s.kv_head_dim * 4;
}

// Residency record for kv_cache_prefix_resident: one bit per (layer, position).
struct KvResident {
    std::size_t layers{};
    std::size_t context{};
    std::vector<std::uint8_t> bits;

    void reset(std::size_t l, std::size_t c) {
        layers = l;
        context = c;
        bits.assign(l * c, 0);
    }
    bool get(std::size_t layer, std::size_t pos) const {
        return bits[layer * context + pos] != 0;
    }
    void set(std::size_t layer, std::size_t pos) { bits[layer * context + pos] = 1; }
    bool covers(std::size_t first, std::size_t count) const {
        if (count == 0) return true;
        if (first + count > context) return false;
        for (std::size_t l = 0; l < layers; ++l) {
            for (std::size_t p = first; p < first + count; ++p) {
                if (!get(l, p)) return false;
            }
        }
        return true;
    }
    void truncate(std::size_t length) {
        for (std::size_t l = 0; l < layers; ++l) {
            for (std::size_t p = length; p < context; ++p) bits[l * context + p] = 0;
        }
    }
};

KvResident& kv_resident() {
    static KvResident r;
    return r;
}

constexpr std::size_t kKvShapeLayersShift = 48;
constexpr std::size_t kKvShapeContextShift = 32;
constexpr std::size_t kKvShapeHeadsShift = 16;

std::uint64_t pack_shape(std::size_t layers, std::size_t context, std::size_t kv_heads,
                         std::size_t head_dim) noexcept {
    return (static_cast<std::uint64_t>(layers & 0xFFFF) << kKvShapeLayersShift) |
           (static_cast<std::uint64_t>(context & 0xFFFF) << kKvShapeContextShift) |
           (static_cast<std::uint64_t>(kv_heads & 0xFFFF) << kKvShapeHeadsShift) |
           static_cast<std::uint64_t>(head_dim & 0xFFFF);
}

}  // namespace

bool kv_configure_locked(State& s, std::size_t layers, std::size_t context, std::size_t kv_heads,
                         std::size_t head_dim) noexcept {
    if (layers == 0 || context == 0 || kv_heads == 0 || head_dim == 0) return false;
    const std::uint64_t shape = pack_shape(layers, context, kv_heads, head_dim);
    if (s.kv_shape.load() == shape) return true;
    const std::uint64_t bytes =
        static_cast<std::uint64_t>(layers) * kv_heads * context * head_dim * 4;
    s.kv_shape.store(0);
    if (!reserve(s, kKvK, bytes) || !reserve(s, kKvV, bytes)) return false;
    s.kv_layers = layers;
    s.kv_context = context;
    s.kv_heads = kv_heads;
    s.kv_head_dim = head_dim;
    kv_resident().reset(layers, context);
    s.kv_shape.store(shape);
    return true;
}

bool kv_ready_locked(State& s, std::size_t layers, std::size_t kv_heads, std::size_t head_dim) noexcept {
    const std::uint64_t shape = s.kv_shape.load(std::memory_order_acquire);
    if (shape == 0) return false;
    const std::uint64_t want_layers = (shape >> kKvShapeLayersShift) & 0xFFFF;
    const std::uint64_t want_heads = (shape >> kKvShapeHeadsShift) & 0xFFFF;
    const std::uint64_t want_dim = shape & 0xFFFF;
    return want_layers == (layers & 0xFFFF) && want_heads == (kv_heads & 0xFFFF) &&
           want_dim == (head_dim & 0xFFFF);
}

}  // namespace zen::d3d12::impl

namespace zen::d3d12 {
// --- rope -------------------------------------------------------------------
bool rope_apply(const float* x, const float* cos, const float* sin, float* out,
                std::size_t heads, std::size_t head_dim, std::size_t pairs,
                bool interleaved_pairs) noexcept {
    return rope_apply_prefill(x, cos, sin, out, 1, heads, head_dim, pairs, interleaved_pairs);
}

bool rope_apply_prefill(const float* x, const float* cos, const float* sin, float* out,
                        std::size_t tokens, std::size_t heads, std::size_t head_dim,
                        std::size_t pairs, bool interleaved_pairs) noexcept {
    auto& s = impl::state();
    std::lock_guard<std::mutex> lock(s.mu);
    if (!impl::init_locked(s)) return false;
    if (!x || !cos || !sin || !out) return false;
    if (heads == 0 || head_dim == 0 || pairs == 0 || pairs * 2 > head_dim) return false;

    const std::uint64_t x_bytes = static_cast<std::uint64_t>(tokens) * heads * head_dim * 4;
    const std::uint64_t t_bytes = static_cast<std::uint64_t>(tokens) * pairs * 4;
    if (!impl::reserve(s, impl::kX, x_bytes) || !impl::reserve(s, impl::kY, x_bytes) ||
        !impl::reserve(s, impl::kAux, t_bytes * 2))
        return false;
    if (!dx::Core::get().write(s.slots[impl::kX], 0, x, x_bytes)) return false;
    if (!dx::Core::get().write(s.slots[impl::kAux], 0, cos, t_bytes)) return false;
    if (!dx::Core::get().write(s.slots[impl::kAux], t_bytes, sin, t_bytes)) return false;

    {
        impl::Params p;
        p.set_u32(0, static_cast<std::uint32_t>(tokens));
        p.set_u32(1, static_cast<std::uint32_t>(heads));
        p.set_u32(2, static_cast<std::uint32_t>(head_dim));
        p.set_u32(3, static_cast<std::uint32_t>(pairs));
        p.set_u32(4, interleaved_pairs ? 1u : 0u);
        p.set_u32(5, static_cast<std::uint32_t>(pairs));
        const std::uint64_t total = tokens * heads * head_dim;
        const unsigned gx =
            std::min<unsigned>(65535u, static_cast<unsigned>((total + 255) / 256));
        if (!impl::run(s, impl::pso_rope(), p, gx, 1, 1,
                       {{&s.slots[impl::kX], 0},
                        {&s.slots[impl::kAux], 0},
                        {&s.slots[impl::kAux], t_bytes}},
                       {{&s.slots[impl::kY], 0}}))
            return false;
    }
    return dx::Core::get().read(s.slots[impl::kY], 0, out, x_bytes);
}

// --- KV cache ---------------------------------------------------------------
bool kv_cache_configure(std::size_t layers, std::size_t context, std::size_t kv_heads,
                        std::size_t head_dim) noexcept {
    auto& s = impl::state();
    std::lock_guard<std::mutex> lock(s.mu);
    if (!impl::init_locked(s)) return false;
    return impl::kv_configure_locked(s, layers, context, kv_heads, head_dim);
}

void kv_cache_reset() noexcept {
    auto& s = impl::state();
    std::lock_guard<std::mutex> lock(s.mu);
    s.kv_shape.store(0);
    impl::kv_resident().truncate(0);
    s.slots[impl::kKvK].reset();
    s.slots[impl::kKvV].reset();
    s.slot_cap[impl::kKvK] = 0;
    s.slot_cap[impl::kKvV] = 0;
}

bool kv_cache_ready(std::size_t layers, std::size_t kv_heads, std::size_t head_dim) noexcept {
    return impl::kv_ready_locked(impl::state(), layers, kv_heads, head_dim);
}

bool kv_cache_prefix_resident(std::size_t first_pos, std::size_t count) noexcept {
    auto& s = impl::state();
    if (s.kv_shape.load() == 0) return false;
    return impl::kv_resident().covers(first_pos, count);
}

bool kv_cache_truncate(std::size_t length) noexcept {
    auto& s = impl::state();
    if (s.kv_shape.load() == 0) return false;
    impl::kv_resident().truncate(length);
    return true;
}

bool kv_cache_append(std::size_t layer, std::size_t pos, const float* k, const float* v,
                     std::size_t kv_heads, std::size_t head_dim) noexcept {
    auto& s = impl::state();
    std::lock_guard<std::mutex> lock(s.mu);
    if (!s.ok || s.kv_shape.load() == 0) return false;
    if (layer >= s.kv_layers || pos >= s.kv_context) return false;
    if (kv_heads != s.kv_heads || head_dim != s.kv_head_dim) return false;

    const std::uint64_t bytes = static_cast<std::uint64_t>(kv_heads) * head_dim * 4;
    if (!impl::reserve(s, impl::kAux, bytes * 2)) return false;
    if (!dx::Core::get().write(s.slots[impl::kAux], 0, k, bytes)) return false;
    if (!dx::Core::get().write(s.slots[impl::kAux], bytes, v, bytes)) return false;
    if (!impl::kv_store_dev(s, {&s.slots[impl::kAux], 0}, {&s.slots[impl::kAux], bytes},
                            {&s.slots[impl::kKvK], layer * impl::kv_stride(s)},
                            {&s.slots[impl::kKvV], layer * impl::kv_stride(s)}, kv_heads,
                            head_dim, s.kv_context, pos))
        return false;
    if (!dx::Core::get().flush()) return false;
    impl::kv_resident().set(layer, pos);
    return true;
}

bool kv_cache_append_batched(const std::size_t* layers, std::size_t num_layers,
                             const std::size_t* positions, const float** ks, const float** vs,
                             std::size_t kv_heads, std::size_t head_dim) noexcept {
    auto& s = impl::state();
    std::lock_guard<std::mutex> lock(s.mu);
    if (!s.ok || s.kv_shape.load() == 0) return false;
    if (!layers || !positions || !ks || !vs || num_layers == 0) return false;
    if (kv_heads != s.kv_heads || head_dim != s.kv_head_dim) return false;

    const std::uint64_t one = static_cast<std::uint64_t>(kv_heads) * head_dim * 4;
    const std::uint64_t need = one * 2 * num_layers;
    if (!impl::reserve(s, impl::kAux, need)) return false;
    for (std::size_t i = 0; i < num_layers; ++i) {
        if (!dx::Core::get().write(s.slots[impl::kAux], i * one * 2, ks[i], one)) return false;
        if (!dx::Core::get().write(s.slots[impl::kAux], i * one * 2 + one, vs[i], one))
            return false;
    }
    const std::uint64_t stride = impl::kv_stride(s);
    for (std::size_t i = 0; i < num_layers; ++i) {
        if (layers[i] >= s.kv_layers || positions[i] >= s.kv_context) return false;
        if (!impl::kv_store_dev(s, {&s.slots[impl::kAux], i * one * 2},
                                {&s.slots[impl::kAux], i * one * 2 + one},
                                {&s.slots[impl::kKvK], layers[i] * stride},
                                {&s.slots[impl::kKvV], layers[i] * stride}, kv_heads, head_dim,
                                s.kv_context, positions[i]))
            return false;
    }
    if (!dx::Core::get().flush()) return false;
    for (std::size_t i = 0; i < num_layers; ++i) impl::kv_resident().set(layers[i], positions[i]);
    return true;
}

// --- attention --------------------------------------------------------------
bool attention_block(const float* q, const float* k, const float* v, const float* cos,
                     const float* sin, float* out, std::size_t heads, std::size_t kv_heads,
                     std::size_t head_dim, std::size_t pairs, std::size_t layer,
                     std::size_t pos, std::size_t first_pos, bool interleaved_pairs) noexcept {
    auto& s = impl::state();
    std::lock_guard<std::mutex> lock(s.mu);
    if (!impl::init_locked(s) || s.kv_shape.load() == 0) return false;
    if (layer >= s.kv_layers || pos >= s.kv_context) return false;

    const std::uint64_t q_bytes = static_cast<std::uint64_t>(heads) * head_dim * 4;
    const std::uint64_t kv_bytes = static_cast<std::uint64_t>(kv_heads) * head_dim * 4;
    impl::ScratchMark mark;
    const std::uint64_t q_in = impl::take(mark, q_bytes);
    const std::uint64_t k_in = impl::take(mark, kv_bytes);
    const std::uint64_t v_in = impl::take(mark, kv_bytes);
    const std::uint64_t q_out = impl::take(mark, q_bytes);
    const std::uint64_t k_out = impl::take(mark, kv_bytes);
    const std::uint64_t attn = impl::take(mark, q_bytes);
    const std::uint64_t tables = impl::take(mark, static_cast<std::uint64_t>(pairs) * 8);
    if (!impl::reserve(s, impl::kScratch, mark.bytes)) return false;

    dx::Core& core = dx::Core::get();
    if (!core.write(s.slots[impl::kScratch], q_in, q, q_bytes)) return false;
    if (!core.write(s.slots[impl::kScratch], k_in, k, kv_bytes)) return false;
    if (!core.write(s.slots[impl::kScratch], v_in, v, kv_bytes)) return false;
    if (!core.write(s.slots[impl::kScratch], tables, cos, pairs * 4)) return false;
    if (!core.write(s.slots[impl::kScratch], tables + pairs * 4, sin, pairs * 4)) return false;

    if (!impl::rope_dev(s, {&s.slots[impl::kScratch], q_in},
                        {&s.slots[impl::kScratch], tables},
                        {&s.slots[impl::kScratch], tables + pairs * 4},
                        {&s.slots[impl::kScratch], q_out}, 1, heads, head_dim, pairs,
                        interleaved_pairs))
        return false;
    if (!impl::rope_dev(s, {&s.slots[impl::kScratch], k_in},
                        {&s.slots[impl::kScratch], tables},
                        {&s.slots[impl::kScratch], tables + pairs * 4},
                        {&s.slots[impl::kScratch], k_out}, 1, kv_heads, head_dim, pairs,
                        interleaved_pairs))
        return false;

    const std::uint64_t stride = impl::kv_stride(s);
    if (!impl::kv_store_dev(s, {&s.slots[impl::kScratch], k_out},
                            {&s.slots[impl::kScratch], v_in},
                            {&s.slots[impl::kKvK], layer * stride},
                            {&s.slots[impl::kKvV], layer * stride}, kv_heads, head_dim,
                            s.kv_context, pos))
        return false;
    const float inv_scale = 1.0f / std::sqrt(static_cast<float>(head_dim));
    if (!impl::attention_dev(s, {&s.slots[impl::kScratch], q_out},
                             {&s.slots[impl::kKvK], layer * stride},
                             {&s.slots[impl::kKvV], layer * stride},
                             {&s.slots[impl::kScratch], attn}, 1, pos, first_pos, heads,
                             kv_heads, head_dim, s.kv_context, inv_scale))
        return false;
    if (!core.flush()) return false;
    impl::kv_resident().set(layer, pos);
    return core.read(s.slots[impl::kScratch], attn, out, q_bytes);
}

bool flash_attention_prefill(const float* q, const float* k, const float* v, float* out,
                             std::size_t tokens, std::size_t heads, std::size_t kv_heads,
                             std::size_t head_dim, float inv_scale, std::size_t layer,
                             std::size_t start_pos, std::size_t kv_context,
                             std::size_t k_cache_heads, std::size_t k_cache_head_dim,
                             bool q_on_device) noexcept {
    auto& s = impl::state();
    std::lock_guard<std::mutex> lock(s.mu);
    if (!impl::init_locked(s) || s.kv_shape.load() == 0 || tokens == 0) return false;
    if (layer >= s.kv_layers) return false;
    if (kv_heads != k_cache_heads || head_dim != k_cache_head_dim) return false;
    (void)kv_context;

    const std::uint64_t q_bytes = static_cast<std::uint64_t>(tokens) * heads * head_dim * 4;
    std::uint64_t q_off = 0;
    if (!q_on_device) {
        if (!q) return false;
        if (!impl::reserve(s, impl::kQ, q_bytes)) return false;
        if (!dx::Core::get().write(s.slots[impl::kQ], 0, q, q_bytes)) return false;
    } else if (!s.slots[impl::kQ].valid() || s.slot_cap[impl::kQ] < q_bytes) {
        return false;
    }
    q_off = 0;

    const bool wants_out = out != nullptr;
    std::uint64_t out_off = 0;
    if (wants_out) {
        if (!impl::reserve(s, impl::kY, q_bytes)) return false;
        out_off = 0;
    }
    const std::uint64_t stride = impl::kv_stride(s);
    const impl::View out_view = wants_out ? impl::View{&s.slots[impl::kY], out_off}
                                          : impl::View{&s.slots[impl::kQ], q_off};
    if (!impl::attention_dev(s, {&s.slots[impl::kQ], q_off},
                             {&s.slots[impl::kKvK], layer * stride},
                             {&s.slots[impl::kKvV], layer * stride}, out_view, tokens,
                             start_pos, 0, heads, kv_heads, head_dim, s.kv_context,
                             inv_scale))
        return false;
    if (!dx::Core::get().flush()) return false;
    if (wants_out) return dx::Core::get().read(s.slots[impl::kY], out_off, out, q_bytes);
    return true;
}

// --- fused decode -----------------------------------------------------------
bool ffn_residual_fused(const std::uint8_t* attn_output, const std::uint8_t* gate,
                        const std::uint8_t* up, const std::uint8_t* down,
                        const float* norm_weight, const float* x, const float* attn_out,
                        float* out, std::size_t hidden, std::size_t attn_width,
                        std::size_t ffn_rows, float epsilon) noexcept {
    auto& s = impl::state();
    std::lock_guard<std::mutex> lock(s.mu);
    if (!impl::init_locked(s)) return false;
    impl::Weight* w_attn = impl::ensure_weight(s, attn_output, hidden, attn_width, impl::Format::q8_0);
    impl::Weight* w_gate = impl::ensure_weight(s, gate, ffn_rows, hidden, impl::Format::q8_0);
    impl::Weight* w_up = impl::ensure_weight(s, up, ffn_rows, hidden, impl::Format::q8_0);
    impl::Weight* w_down = impl::ensure_weight(s, down, hidden, ffn_rows, impl::Format::q8_0);
    if (!w_attn || !w_gate || !w_up || !w_down) return false;

    impl::ScratchMark mark;
    const std::uint64_t x_off = impl::take(mark, hidden * 4);
    const std::uint64_t a_off = impl::take(mark, attn_width * 4);
    const std::uint64_t nw_off = impl::take(mark, hidden * 4);
    const std::uint64_t t0 = impl::take(mark, hidden * 4);
    const std::uint64_t h1 = impl::take(mark, hidden * 4);
    const std::uint64_t h2 = impl::take(mark, hidden * 4);
    const std::uint64_t g_off = impl::take(mark, ffn_rows * 4);
    const std::uint64_t u_off = impl::take(mark, ffn_rows * 4);
    const std::uint64_t f_off = impl::take(mark, ffn_rows * 4);
    const std::uint64_t d_off = impl::take(mark, hidden * 4);
    const std::uint64_t o_off = impl::take(mark, hidden * 4);
    if (!impl::reserve(s, impl::kScratch, mark.bytes)) return false;

    dx::Core& core = dx::Core::get();
    if (!core.write(s.slots[impl::kScratch], x_off, x, hidden * 4)) return false;
    if (!core.write(s.slots[impl::kScratch], a_off, attn_out, attn_width * 4)) return false;
    if (!core.write(s.slots[impl::kScratch], nw_off, norm_weight, hidden * 4)) return false;

    auto& sc = s.slots[impl::kScratch];
    // t0 = attn_out @ attn_output
    if (!impl::gemm_dev(s, w_attn, {&sc, a_off}, 0, {&sc, t0}, 1, hidden)) return false;
    if (!impl::add_dev(s, {&sc, t0}, {&sc, x_off}, {&sc, h1}, hidden)) return false;
    if (!impl::rms_dev(s, {&sc, h1}, {&sc, nw_off}, {&sc, h2}, 1, hidden, epsilon)) return false;
    if (!impl::gemm_dev(s, w_gate, {&sc, h2}, 0, {&sc, g_off}, 1, ffn_rows)) return false;
    if (!impl::gemm_dev(s, w_up, {&sc, h2}, 0, {&sc, u_off}, 1, ffn_rows)) return false;
    if (!impl::silu_dev(s, {&sc, g_off}, {&sc, u_off}, {&sc, f_off}, ffn_rows)) return false;
    if (!impl::gemm_dev(s, w_down, {&sc, f_off}, 0, {&sc, d_off}, 1, hidden)) return false;
    if (!impl::add_dev(s, {&sc, h1}, {&sc, d_off}, {&sc, o_off}, hidden)) return false;
    if (!core.flush()) return false;
    return core.read(sc, o_off, out, hidden * 4);
}

bool layer_decode(const std::uint8_t* q_w, const std::uint8_t* k_w, const std::uint8_t* v_w,
                  const std::uint8_t* o_w, const std::uint8_t* gate_w, const std::uint8_t* up_w,
                  const std::uint8_t* down_w, const float* attn_norm_w, const float* ffn_norm_w,
                  const float* cos, const float* sin, std::size_t pairs, const float* x,
                  float* out, std::size_t layer, std::size_t pos, std::size_t first_pos,
                  std::size_t hidden, std::size_t heads, std::size_t kv_heads,
                  std::size_t head_dim, std::size_t ffn_rows, float epsilon,
                  bool interleaved_pairs) noexcept {
    auto& s = impl::state();
    std::lock_guard<std::mutex> lock(s.mu);
    if (!impl::init_locked(s) || s.kv_shape.load() == 0) return false;

    const std::size_t kv_width = kv_heads * head_dim;
    const std::size_t q_width = heads * head_dim;
    impl::Weight* wq = impl::ensure_weight(s, q_w, q_width, hidden, impl::Format::q8_0);
    impl::Weight* wk = impl::ensure_weight(s, k_w, kv_width, hidden, impl::Format::q8_0);
    impl::Weight* wv = impl::ensure_weight(s, v_w, kv_width, hidden, impl::Format::q8_0);
    impl::Weight* wo = impl::ensure_weight(s, o_w, hidden, q_width, impl::Format::q8_0);
    impl::Weight* wg = impl::ensure_weight(s, gate_w, ffn_rows, hidden, impl::Format::q8_0);
    impl::Weight* wu = impl::ensure_weight(s, up_w, ffn_rows, hidden, impl::Format::q8_0);
    impl::Weight* wd = impl::ensure_weight(s, down_w, hidden, ffn_rows, impl::Format::q8_0);
    if (!wq || !wk || !wv || !wo || !wg || !wu || !wd) return false;

    impl::ScratchMark mark;
    const std::uint64_t x_off = impl::take(mark, hidden * 4);
    const std::uint64_t an_off = impl::take(mark, hidden * 4);
    const std::uint64_t fn_off = impl::take(mark, hidden * 4);
    const std::uint64_t h_off = impl::take(mark, hidden * 4);
    const std::uint64_t q_off = impl::take(mark, q_width * 4);
    const std::uint64_t k_off = impl::take(mark, kv_width * 4);
    const std::uint64_t v_off = impl::take(mark, kv_width * 4);
    const std::uint64_t qr_off = impl::take(mark, q_width * 4);
    const std::uint64_t kr_off = impl::take(mark, kv_width * 4);
    const std::uint64_t cos_off = impl::take(mark, pairs * 4);
    const std::uint64_t sin_off = impl::take(mark, pairs * 4);
    const std::uint64_t attn_off = impl::take(mark, q_width * 4);
    const std::uint64_t t0 = impl::take(mark, hidden * 4);
    const std::uint64_t h1 = impl::take(mark, hidden * 4);
    const std::uint64_t h2 = impl::take(mark, hidden * 4);
    const std::uint64_t g_off = impl::take(mark, ffn_rows * 4);
    const std::uint64_t u_off = impl::take(mark, ffn_rows * 4);
    const std::uint64_t f_off = impl::take(mark, ffn_rows * 4);
    const std::uint64_t dvec = impl::take(mark, hidden * 4);
    const std::uint64_t out_off = impl::take(mark, hidden * 4);
    if (!impl::reserve(s, impl::kScratch, mark.bytes)) return false;

    dx::Core& core = dx::Core::get();
    auto& sc = s.slots[impl::kScratch];
    if (!core.write(sc, x_off, x, hidden * 4)) return false;
    if (!core.write(sc, an_off, attn_norm_w, hidden * 4)) return false;
    if (!core.write(sc, fn_off, ffn_norm_w, hidden * 4)) return false;
    if (!core.write(sc, cos_off, cos, pairs * 4)) return false;
    if (!core.write(sc, sin_off, sin, pairs * 4)) return false;

    if (!impl::rms_dev(s, {&sc, x_off}, {&sc, an_off}, {&sc, h_off}, 1, hidden, epsilon))
        return false;
    if (!impl::gemm_dev(s, wq, {&sc, h_off}, 0, {&sc, q_off}, 1, q_width)) return false;
    if (!impl::gemm_dev(s, wk, {&sc, h_off}, 0, {&sc, k_off}, 1, kv_width)) return false;
    if (!impl::gemm_dev(s, wv, {&sc, h_off}, 0, {&sc, v_off}, 1, kv_width)) return false;
    if (!impl::rope_dev(s, {&sc, q_off}, {&sc, cos_off}, {&sc, sin_off}, {&sc, qr_off}, 1,
                        heads, head_dim, pairs, interleaved_pairs))
        return false;
    if (!impl::rope_dev(s, {&sc, k_off}, {&sc, cos_off}, {&sc, sin_off}, {&sc, kr_off}, 1,
                        kv_heads, head_dim, pairs, interleaved_pairs))
        return false;

    const std::uint64_t stride = impl::kv_stride(s);
    if (!impl::kv_store_dev(s, {&sc, kr_off}, {&sc, v_off}, {&s.slots[impl::kKvK], layer * stride},
                            {&s.slots[impl::kKvV], layer * stride}, kv_heads, head_dim,
                            s.kv_context, pos))
        return false;
    const float inv_scale = 1.0f / std::sqrt(static_cast<float>(head_dim));
    if (!impl::attention_dev(s, {&sc, qr_off}, {&s.slots[impl::kKvK], layer * stride},
                             {&s.slots[impl::kKvV], layer * stride}, {&sc, attn_off}, 1, pos,
                             first_pos, heads, kv_heads, head_dim, s.kv_context, inv_scale))
        return false;

    if (!impl::gemm_dev(s, wo, {&sc, attn_off}, 0, {&sc, t0}, 1, hidden)) return false;
    if (!impl::add_dev(s, {&sc, t0}, {&sc, x_off}, {&sc, h1}, hidden)) return false;
    if (!impl::rms_dev(s, {&sc, h1}, {&sc, fn_off}, {&sc, h2}, 1, hidden, epsilon)) return false;
    if (!impl::gemm_dev(s, wg, {&sc, h2}, 0, {&sc, g_off}, 1, ffn_rows)) return false;
    if (!impl::gemm_dev(s, wu, {&sc, h2}, 0, {&sc, u_off}, 1, ffn_rows)) return false;
    if (!impl::silu_dev(s, {&sc, g_off}, {&sc, u_off}, {&sc, f_off}, ffn_rows)) return false;
    if (!impl::gemm_dev(s, wd, {&sc, f_off}, 0, {&sc, dvec}, 1, hidden)) return false;
    if (!impl::add_dev(s, {&sc, h1}, {&sc, dvec}, {&sc, out_off}, hidden)) return false;
    if (!core.flush()) return false;
    impl::kv_resident().set(layer, pos);
    return core.read(sc, out_off, out, hidden * 4);
}


// Debug-only: copies one layer of the device KV cache back to the host so a
// harness can prove where a store landed. Not part of the backend contract.
bool debug_read_kv(std::size_t layer, float* k, float* v) noexcept {
    auto& s = impl::state();
    std::lock_guard<std::mutex> lock(s.mu);
    if (s.kv_shape.load() == 0 || layer >= s.kv_layers) return false;
    const std::uint64_t stride = impl::kv_stride(s);
    return dx::Core::get().read(s.slots[impl::kKvK], layer * stride, k, stride) &&
           dx::Core::get().read(s.slots[impl::kKvV], layer * stride, v, stride);
}

}  // namespace zen::d3d12
