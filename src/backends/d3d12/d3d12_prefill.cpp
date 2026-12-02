// ZenInfer Direct3D 12 backend - layer pipelines and prefill.
//
// The point of this file is submission count. A decode layer here is one command
// list with ~16 dispatches and one fence wait; the previous backend submitted
// several times per layer, and on an Intel iGPU each of those round trips costs
// more than the kernel it carries.
#include "dx_backend_impl.h"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <vector>

namespace zen::d3d12::impl {
namespace {

bool rms_dev(State& s, View x, View weight, View y, std::size_t rows, std::size_t columns,
             float epsilon) {
    Params p;
    p.set_u32(0, static_cast<std::uint32_t>(rows));
    p.set_u32(1, static_cast<std::uint32_t>(columns));
    p.set_f32(4, epsilon);
    return run(s, pso_rmsnorm(), p, static_cast<unsigned>(rows), 1, 1, {x, weight}, {y});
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

bool gemm_dev(State& s, Weight* w, View x, View y, std::size_t tokens, std::size_t rows) {
    Params p;
    p.set_u32(0, static_cast<std::uint32_t>(rows));
    p.set_u32(1, w->blocks_per_row);
    p.set_u32(2, static_cast<std::uint32_t>(tokens));
    ID3D12PipelineState* pso = (tokens == 1) ? pso_matvec_q8() : pso_matmul_q8();
    if (!pso) return false;
    const unsigned gx = static_cast<unsigned>((rows + 7) / 8);
    const unsigned gy = (tokens == 1) ? 1u : static_cast<unsigned>((tokens + 7) / 8);
    return run(s, pso, p, gx, gy, 1, {{&w->buf, 0}, {&w->buf, w->scale_offset}, x}, {y});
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
    const unsigned gx = std::min<unsigned>(65535u, static_cast<unsigned>((total + 255) / 256));
    return run(s, pso_rope(), p, gx, 1, 1, {x, cos_t, sin_t}, {out});
}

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

std::uint64_t kv_stride(const State& s) {
    return static_cast<std::uint64_t>(s.kv_heads) * s.kv_context * s.kv_head_dim * 4;
}

struct Offsets {
    std::uint64_t h_a{}, h_b{};
    std::uint64_t an{}, fn{};
    std::uint64_t q{}, k{}, v{};
    std::uint64_t qr{}, kr{};
    std::uint64_t attn{};
    std::uint64_t t0{}, h1{}, h2{};
    std::uint64_t g{}, u{}, f{};
    std::uint64_t dn{}, out{};
    std::uint64_t cos{}, sin{};
    std::uint64_t total{};
};

Offsets plan_offsets(std::size_t tokens, std::size_t hidden, std::size_t q_width,
                     std::size_t kv_width, std::size_t ffn_rows, std::size_t pairs,
                     std::size_t heads, std::size_t kv_heads, std::size_t head_dim) {
    (void)heads;
    (void)kv_heads;
    (void)head_dim;
    Offsets o;
    const std::uint64_t f = 4;
    auto take = [&](std::uint64_t count) {
        const std::uint64_t at = o.total;
        o.total = dx::align_up(o.total + count * f, 256);
        return at;
    };
    o.h_a = take(tokens * hidden);
    o.h_b = take(tokens * hidden);
    o.an = take(hidden);
    o.fn = take(hidden);
    o.q = take(tokens * q_width);
    o.k = take(tokens * kv_width);
    o.v = take(tokens * kv_width);
    o.qr = take(tokens * q_width);
    o.kr = take(tokens * kv_width);
    o.attn = take(tokens * q_width);
    o.t0 = take(tokens * hidden);
    o.h1 = take(tokens * hidden);
    o.h2 = take(tokens * hidden);
    o.g = take(tokens * ffn_rows);
    o.u = take(tokens * ffn_rows);
    o.f = take(tokens * ffn_rows);
    o.dn = take(tokens * hidden);
    o.out = take(tokens * hidden);
    o.cos = take(tokens * pairs);
    o.sin = take(tokens * pairs);
    return o;
}

struct LayerW {
    Weight* q{};
    Weight* k{};
    Weight* v{};
    Weight* o{};
    Weight* gate{};
    Weight* up{};
    Weight* down{};
};

bool fetch_layer(State& s, const LayerDecodeParams& l, std::size_t hidden, std::size_t q_width,
                 std::size_t kv_width, std::size_t ffn_rows, LayerW& w) {
    w.q = ensure_weight(s, l.q_w, q_width, hidden, Format::q8_0);
    w.k = ensure_weight(s, l.k_w, kv_width, hidden, Format::q8_0);
    w.v = ensure_weight(s, l.v_w, kv_width, hidden, Format::q8_0);
    w.o = ensure_weight(s, l.o_w, hidden, q_width, Format::q8_0);
    w.gate = ensure_weight(s, l.gate_w, ffn_rows, hidden, Format::q8_0);
    w.up = ensure_weight(s, l.up_w, ffn_rows, hidden, Format::q8_0);
    w.down = ensure_weight(s, l.down_w, hidden, ffn_rows, Format::q8_0);
    return w.q && w.k && w.v && w.o && w.gate && w.up && w.down;
}

// Records one transformer layer from a device-resident input to a device-resident
// output. Used by decode and prefill alike; `tokens` selects matvec or matmul.
bool record_layer(State& s, const Offsets& o, const LayerW& w, const LayerDecodeParams& l,
                  std::size_t tokens, std::size_t hidden, std::size_t heads,
                  std::size_t kv_heads, std::size_t head_dim, std::size_t ffn_rows,
                  float epsilon, std::uint64_t h_in, std::uint64_t h_out,
                  const float* cos, const float* sin, bool interleaved) {
    const std::size_t q_width = heads * head_dim;
    const std::size_t kv_width = kv_heads * head_dim;
    auto& sc = s.slots[kScratch];
    dx::Core& core = dx::Core::get();

    const std::uint64_t cos_bytes = static_cast<std::uint64_t>(tokens) * l.pairs * 4;
    if (!core.write(sc, o.an, l.attn_norm_w, hidden * 4)) return false;
    if (!core.write(sc, o.fn, l.ffn_norm_w, hidden * 4)) return false;
    if (!core.write(sc, o.cos, cos, cos_bytes)) return false;
    if (!core.write(sc, o.sin, sin, cos_bytes)) return false;

    if (!rms_dev(s, {&sc, h_in}, {&sc, o.an}, {&sc, o.h1}, tokens, hidden, epsilon)) return false;
    if (!gemm_dev(s, w.q, {&sc, o.h1}, {&sc, o.q}, tokens, q_width)) return false;
    if (!gemm_dev(s, w.k, {&sc, o.h1}, {&sc, o.k}, tokens, kv_width)) return false;
    if (!gemm_dev(s, w.v, {&sc, o.h1}, {&sc, o.v}, tokens, kv_width)) return false;

    // Per-head RMS normalisation (Qwen3-style) applies to q and k before RoPE.
    if (l.q_norm_w && l.k_norm_w) {
        if (!core.write(sc, o.total, l.q_norm_w, head_dim * 4)) return false;
        const std::uint64_t qn = o.total;
        if (!core.write(sc, o.total + head_dim * 4, l.k_norm_w, head_dim * 4)) return false;
        const std::uint64_t kn = o.total + head_dim * 4;
        if (!rms_dev(s, {&sc, o.q}, {&sc, qn}, {&sc, o.qr}, tokens * heads, head_dim, epsilon))
            return false;
        if (!rms_dev(s, {&sc, o.k}, {&sc, kn}, {&sc, o.kr}, tokens * kv_heads, head_dim, epsilon))
            return false;
        // Rope rotates from the normalised copy into the quantised buffer.
        if (!rope_dev(s, {&sc, o.qr}, {&sc, o.cos}, {&sc, o.sin}, {&sc, o.q}, tokens, heads,
                      head_dim, l.pairs, interleaved))
            return false;
        if (!rope_dev(s, {&sc, o.kr}, {&sc, o.cos}, {&sc, o.sin}, {&sc, o.k}, tokens, kv_heads,
                      head_dim, l.pairs, interleaved))
            return false;
    } else {
        if (!rope_dev(s, {&sc, o.q}, {&sc, o.cos}, {&sc, o.sin}, {&sc, o.qr}, tokens, heads,
                      head_dim, l.pairs, interleaved))
            return false;
        if (!rope_dev(s, {&sc, o.k}, {&sc, o.cos}, {&sc, o.sin}, {&sc, o.kr}, tokens, kv_heads,
                      head_dim, l.pairs, interleaved))
            return false;
    }

    const std::uint64_t stride = kv_stride(s);
    for (std::size_t t = 0; t < tokens; ++t) {
        const std::uint64_t ksrc = o.kr + t * kv_width * 4;
        const std::uint64_t vsrc = o.v + t * kv_width * 4;
        if (!kv_store_dev(s, {&sc, ksrc}, {&sc, vsrc},
                          {&s.slots[kKvK], l.layer * stride}, {&s.slots[kKvV], l.layer * stride},
                          kv_heads, head_dim, s.kv_context, l.pos + t))
            return false;
    }

    const float inv_scale = 1.0f / std::sqrt(static_cast<float>(head_dim));
    if (!attention_dev(s, {&sc, o.qr}, {&s.slots[kKvK], l.layer * stride},
                       {&s.slots[kKvV], l.layer * stride}, {&sc, o.attn}, tokens,
                       l.pos, l.first_pos, heads, kv_heads, head_dim, s.kv_context, inv_scale))
        return false;

    if (!gemm_dev(s, w.o, {&sc, o.attn}, {&sc, o.t0}, tokens, hidden)) return false;
    if (!add_dev(s, {&sc, o.t0}, {&sc, h_in}, {&sc, o.h1}, tokens * hidden)) return false;
    if (!rms_dev(s, {&sc, o.h1}, {&sc, o.fn}, {&sc, o.h2}, tokens, hidden, epsilon)) return false;
    if (!gemm_dev(s, w.gate, {&sc, o.h2}, {&sc, o.g}, tokens, ffn_rows)) return false;
    if (!gemm_dev(s, w.up, {&sc, o.h2}, {&sc, o.u}, tokens, ffn_rows)) return false;
    if (!silu_dev(s, {&sc, o.g}, {&sc, o.u}, {&sc, o.f}, tokens * ffn_rows)) return false;
    if (!gemm_dev(s, w.down, {&sc, o.f}, {&sc, o.dn}, tokens, hidden)) return false;
    return add_dev(s, {&sc, o.h1}, {&sc, o.dn}, {&sc, h_out}, tokens * hidden);
}

bool pipeline_impl(State& s, const LayerDecodeParams* layers, std::size_t num_layers,
                   const float* input, float* output, std::size_t hidden, std::size_t heads,
                   std::size_t kv_heads, std::size_t head_dim, std::size_t ffn_rows,
                   float epsilon, const float* cos_arg, const float* sin_arg,
                   std::size_t pairs_arg, LmHeadFuse* lm) {
    if (!layers || num_layers == 0 || !input || !output) return false;
    if (!init_locked(s) || s.kv_shape.load() == 0) return false;

    const std::size_t q_width = heads * head_dim;
    const std::size_t kv_width = kv_heads * head_dim;
    const std::size_t pairs = pairs_arg ? pairs_arg : layers[0].pairs;
    Offsets o = plan_offsets(1, hidden, q_width, kv_width, ffn_rows, pairs, heads, kv_heads,
                             head_dim);
    // Norm vectors for the per-head case live past the planned regions.
    const std::uint64_t extra = (layers[0].q_norm_w && layers[0].k_norm_w) ? head_dim * 8 : 0;
    if (!reserve(s, kScratch, o.total + extra)) return false;
    auto& sc = s.slots[kScratch];
    if (!dx::Core::get().write(sc, o.h_a, input, hidden * 4)) return false;

    std::uint64_t h_in = o.h_a;
    std::uint64_t h_out = o.h_b;
    for (std::size_t i = 0; i < num_layers; ++i) {
        const LayerDecodeParams& l = layers[i];
        LayerW w;
        if (!fetch_layer(s, l, hidden, q_width, kv_width, ffn_rows, w)) return false;
        const float* cos = cos_arg ? cos_arg : l.cos;
        const float* sin = sin_arg ? sin_arg : l.sin;
        if (!record_layer(s, o, w, l, 1, hidden, heads, kv_heads, head_dim, ffn_rows, epsilon,
                          h_in, h_out, cos, sin, l.rope_pairs_adjacent != 0))
            return false;
        std::swap(h_in, h_out);
    }

    if (lm && lm->fused && lm->output_norm_w && lm->lm_head_w && lm->vocab_rows > 0) {
        Weight* wl = ensure_weight(s, lm->lm_head_w, lm->vocab_rows, hidden, Format::q8_0);
        if (wl) {
            const std::uint64_t nw = o.total;
            const std::uint64_t final_h = o.total + hidden * 4;
            const std::uint64_t logits = o.total + hidden * 8;
            if (!reserve(s, kScratch, logits + static_cast<std::uint64_t>(lm->vocab_rows) * 4))
                return false;
            auto& sc2 = s.slots[kScratch];
            if (dx::Core::get().write(sc2, nw, lm->output_norm_w, hidden * 4) &&
                rms_dev(s, {&sc2, h_in}, {&sc2, nw}, {&sc2, final_h}, 1, hidden,
                        lm->epsilon) &&
                gemm_dev(s, wl, {&sc2, final_h}, {&sc2, logits}, 1, lm->vocab_rows) &&
                dx::Core::get().flush()) {
                if (dx::Core::get().read(sc2, logits, lm->logits,
                                         static_cast<std::uint64_t>(lm->vocab_rows) * 4)) {
                    lm->fused = true;
                }
            }
        }
    }

    if (!dx::Core::get().flush()) return false;
    return dx::Core::get().read(sc, h_in, output, hidden * 4);
}

}  // namespace

bool pipeline_entry(State& s, const LayerDecodeParams* layers, std::size_t num_layers,
                    const float* input, float* output, const float* cos, const float* sin,
                    std::size_t pairs, std::size_t hidden, std::size_t heads,
                    std::size_t kv_heads, std::size_t head_dim, std::size_t ffn_rows,
                    float epsilon, LmHeadFuse* lm) {
    return pipeline_impl(s, layers, num_layers, input, output, hidden, heads, kv_heads,
                         head_dim, ffn_rows, epsilon, cos, sin, pairs, lm);
}

bool ffn_prefill_entry(State& s, const std::uint8_t* attn_output, const std::uint8_t* gate,
                       const std::uint8_t* up, const std::uint8_t* down, const float* norm_weight,
                       const float* x, const float* attn_out, float* out, std::size_t tokens,
                       std::size_t hidden, std::size_t attn_width, std::size_t ffn_rows,
                       float epsilon, bool attn_on_device) {
    if (!init_locked(s)) return false;
    Weight* wa = ensure_weight(s, attn_output, hidden, attn_width, Format::q8_0);
    Weight* wg = ensure_weight(s, gate, ffn_rows, hidden, Format::q8_0);
    Weight* wu = ensure_weight(s, up, ffn_rows, hidden, Format::q8_0);
    Weight* wd = ensure_weight(s, down, hidden, ffn_rows, Format::q8_0);
    if (!wa || !wg || !wu || !wd) return false;

    const std::uint64_t f = 4;
    std::uint64_t total = 0;
    auto take = [&](std::uint64_t count) {
        const std::uint64_t at = total;
        total = dx::align_up(total + count * f, 256);
        return at;
    };
    const std::uint64_t x_off = take(tokens * hidden);
    const std::uint64_t a_off = take(tokens * attn_width);
    const std::uint64_t nw = take(hidden);
    const std::uint64_t h1 = take(tokens * hidden);
    const std::uint64_t h2 = take(tokens * hidden);
    const std::uint64_t g = take(tokens * ffn_rows);
    const std::uint64_t u = take(tokens * ffn_rows);
    const std::uint64_t fv = take(tokens * ffn_rows);
    const std::uint64_t d = take(tokens * hidden);
    const std::uint64_t o = take(tokens * hidden);
    if (!reserve(s, kScratch, total)) return false;
    auto& sc = s.slots[kScratch];
    dx::Core& core = dx::Core::get();

    if (!core.write(sc, x_off, x, tokens * hidden * f)) return false;
    if (!core.write(sc, nw, norm_weight, hidden * f)) return false;
    if (!attn_on_device) {
        if (!attn_out) return false;
        if (!core.write(sc, a_off, attn_out, tokens * attn_width * f)) return false;
    }

    View attn = attn_on_device ? View{&s.slots[kQ], 0} : View{&sc, a_off};
    if (!gemm_dev(s, wa, attn, {&sc, h1}, tokens, hidden)) return false;
    if (!add_dev(s, {&sc, h1}, {&sc, x_off}, {&sc, h1}, tokens * hidden)) return false;
    if (!rms_dev(s, {&sc, h1}, {&sc, nw}, {&sc, h2}, tokens, hidden, epsilon)) return false;
    if (!gemm_dev(s, wg, {&sc, h2}, {&sc, g}, tokens, ffn_rows)) return false;
    if (!gemm_dev(s, wu, {&sc, h2}, {&sc, u}, tokens, ffn_rows)) return false;
    if (!silu_dev(s, {&sc, g}, {&sc, u}, {&sc, fv}, tokens * ffn_rows)) return false;
    if (!gemm_dev(s, wd, {&sc, fv}, {&sc, d}, tokens, hidden)) return false;
    if (!add_dev(s, {&sc, h1}, {&sc, d}, {&sc, o}, tokens * hidden)) return false;
    if (!core.flush()) return false;
    if (out) return core.read(sc, o, out, tokens * hidden * f);
    // The residual stays in device scratch for the next layer.
    s.residual_resident = true;
    return true;
}

}  // namespace zen::d3d12::impl

namespace zen::d3d12 {
bool layer_decode_pipeline(const LayerDecodeParams* layers, std::size_t num_layers,
                           const float* input, float* output, const float* cos, const float* sin,
                           std::size_t pairs, std::size_t hidden, std::size_t heads,
                           std::size_t kv_heads, std::size_t head_dim, std::size_t ffn_rows,
                           float epsilon) noexcept {
    auto& s = impl::state();
    std::lock_guard<std::mutex> lock(s.mu);
    return impl::pipeline_entry(s, layers, num_layers, input, output, cos, sin, pairs, hidden,
                                heads, kv_heads, head_dim, ffn_rows, epsilon, nullptr);
}

bool layer_decode_pipeline(const LayerDecodeParams* layers, std::size_t num_layers,
                           const float* input, float* output, std::size_t hidden,
                           std::size_t heads, std::size_t kv_heads, std::size_t head_dim,
                           std::size_t ffn_rows, float epsilon) noexcept {
    return layer_decode_pipeline(layers, num_layers, input, output, nullptr, nullptr, 0, hidden,
                                 heads, kv_heads, head_dim, ffn_rows, epsilon);
}

bool layer_decode_pipeline(const LayerDecodeParams* layers, std::size_t num_layers,
                           const float* input, float* output, std::size_t hidden,
                           std::size_t heads, std::size_t kv_heads, std::size_t head_dim,
                           std::size_t ffn_rows, float epsilon,
                           const LmHeadFuse* lm) noexcept {
    auto& s = impl::state();
    std::lock_guard<std::mutex> lock(s.mu);
    LmHeadFuse copy{};
    if (lm) {
        copy = *lm;
        if (!impl::env_lm_fuse_enabled()) copy.fused = false;
    }
    const bool ok = impl::pipeline_entry(s, layers, num_layers, input, output, nullptr, nullptr,
                                         0, hidden, heads, kv_heads, head_dim, ffn_rows,
                                         epsilon, lm ? &copy : nullptr);
    if (lm) *const_cast<LmHeadFuse*>(lm) = copy;
    return ok;
}

bool ffn_prefill_fused(const std::uint8_t* attn_output, const std::uint8_t* gate,
                       const std::uint8_t* up, const std::uint8_t* down,
                       const float* norm_weight, const float* x, const float* attn_out,
                       float* out, std::size_t tokens, std::size_t hidden,
                       std::size_t attn_width, std::size_t ffn_rows, float epsilon,
                       bool attn_on_device) noexcept {
    auto& s = impl::state();
    std::lock_guard<std::mutex> lock(s.mu);
    return impl::ffn_prefill_entry(s, attn_output, gate, up, down, norm_weight, x, attn_out, out,
                                   tokens, hidden, attn_width, ffn_rows, epsilon,
                                   attn_on_device);
}

bool gemv_q8_0_ffn(const std::uint8_t* gate, const std::uint8_t* up, const std::uint8_t* down,
                   const float* x, float* y, std::size_t ffn_rows, std::size_t columns,
                   std::size_t out_rows) noexcept {
    auto& s = impl::state();
    std::lock_guard<std::mutex> lock(s.mu);
    if (!impl::init_locked(s)) return false;
    impl::Weight* wg = impl::ensure_weight(s, gate, ffn_rows, columns, impl::Format::q8_0);
    impl::Weight* wu = impl::ensure_weight(s, up, ffn_rows, columns, impl::Format::q8_0);
    impl::Weight* wd = impl::ensure_weight(s, down, out_rows, ffn_rows, impl::Format::q8_0);
    if (!wg || !wu || !wd) return false;

    std::uint64_t total = 0;
    auto take = [&](std::uint64_t bytes) {
        const std::uint64_t at = total;
        total = dx::align_up(total + bytes, 256);
        return at;
    };
    const std::uint64_t x_off = take(columns * 4);
    const std::uint64_t g = take(ffn_rows * 4);
    const std::uint64_t u = take(ffn_rows * 4);
    const std::uint64_t fv = take(ffn_rows * 4);
    const std::uint64_t d = take(out_rows * 4);
    if (!impl::reserve(s, impl::kScratch, total)) return false;
    auto& sc = s.slots[impl::kScratch];
    if (!dx::Core::get().write(sc, x_off, x, columns * 4)) return false;

    impl::Params p;
    p.set_u32(0, static_cast<std::uint32_t>(ffn_rows));
    p.set_u32(1, wg->blocks_per_row);
    p.set_u32(2, 1);
    ID3D12PipelineState* pso = impl::pso_matvec_q8();
    if (!pso) return false;
    const unsigned gx = static_cast<unsigned>((ffn_rows + 7) / 8);
    if (!impl::run(s, pso, p, gx, 1, 1,
                   {{&wg->buf, 0}, {&wg->buf, wg->scale_offset}, {&sc, x_off}}, {{&sc, g}}))
        return false;
    if (!impl::run(s, pso, p, gx, 1, 1,
                   {{&wu->buf, 0}, {&wu->buf, wu->scale_offset}, {&sc, x_off}}, {{&sc, u}}))
        return false;
    impl::Params ps;
    ps.set_u32(0, static_cast<std::uint32_t>(ffn_rows));
    const unsigned sgx = std::min<unsigned>(65535u, (ffn_rows + 255u) / 256u);
    if (!impl::run(s, impl::pso_silu_mul(), ps, sgx, 1, 1, {{&sc, g}, {&sc, u}}, {{&sc, fv}}))
        return false;
    impl::Params pd;
    pd.set_u32(0, static_cast<std::uint32_t>(out_rows));
    pd.set_u32(1, wd->blocks_per_row);
    pd.set_u32(2, 1);
    const unsigned dgx = static_cast<unsigned>((out_rows + 7) / 8);
    if (!impl::run(s, pso, pd, dgx, 1, 1,
                   {{&wd->buf, 0}, {&wd->buf, wd->scale_offset}, {&sc, fv}}, {{&sc, d}}))
        return false;
    if (!dx::Core::get().flush()) return false;
    return dx::Core::get().read(sc, d, y, out_rows * 4);
}

bool attn_prefill_front(const float* x, const float* norm_weight, std::size_t hidden,
                        const std::uint8_t* q_w, const std::uint8_t* k_w,
                        const std::uint8_t* v_w, std::size_t q_width, std::size_t kv_width,
                        const float* q_norm, const float* k_norm, std::size_t tokens,
                        std::size_t heads, std::size_t kv_heads, std::size_t head_dim,
                        std::size_t pairs, bool interleaved, const float* cos, const float* sin,
                        std::size_t layer, std::size_t start_pos, float epsilon, float inv_scale,
                        const PrefillFfn* ffn) noexcept {
    auto& s = impl::state();
    std::lock_guard<std::mutex> lock(s.mu);
    if (!impl::init_locked(s) || s.kv_shape.load() == 0) return false;
    if (!x || !norm_weight || !cos || !sin || tokens == 0) return false;
    (void)inv_scale;

    impl::Weight* wq = impl::ensure_weight(s, q_w, q_width, hidden, impl::Format::q8_0);
    impl::Weight* wk = impl::ensure_weight(s, k_w, kv_width, hidden, impl::Format::q8_0);
    impl::Weight* wv = impl::ensure_weight(s, v_w, kv_width, hidden, impl::Format::q8_0);
    if (!wq || !wk || !wv) return false;

    const std::uint64_t f = 4;
    std::uint64_t total = 0;
    auto take = [&](std::uint64_t count) {
        const std::uint64_t at = total;
        total = dx::align_up(total + count * f, 256);
        return at;
    };
    const std::uint64_t x_off = take(tokens * hidden);
    const std::uint64_t nw = take(hidden);
    const std::uint64_t h = take(tokens * hidden);
    const std::uint64_t q = take(tokens * q_width);
    const std::uint64_t k = take(tokens * kv_width);
    const std::uint64_t v = take(tokens * kv_width);
    const std::uint64_t qr = take(tokens * q_width);
    const std::uint64_t kr = take(tokens * kv_width);
    const std::uint64_t cos_off = take(tokens * pairs);
    const std::uint64_t sin_off = take(tokens * pairs);
    if (!impl::reserve(s, impl::kScratch, total)) return false;
    if (!impl::reserve(s, impl::kQ, static_cast<std::uint64_t>(tokens) * heads * head_dim * f))
        return false;

    auto& sc = s.slots[impl::kScratch];
    dx::Core& core = dx::Core::get();
    if (!core.write(sc, x_off, x, tokens * hidden * f)) return false;
    if (!core.write(sc, nw, norm_weight, hidden * f)) return false;
    if (!core.write(sc, cos_off, cos, tokens * pairs * f)) return false;
    if (!core.write(sc, sin_off, sin, tokens * pairs * f)) return false;

    impl::Params p;
    p.set_u32(0, static_cast<std::uint32_t>(tokens));
    p.set_u32(1, static_cast<std::uint32_t>(hidden));
    p.set_f32(4, epsilon);
    if (!impl::run(s, impl::pso_rmsnorm(), p, static_cast<unsigned>(tokens), 1, 1,
                   {{&sc, x_off}, {&sc, nw}}, {{&sc, h}}))
        return false;

    auto gemm = [&](impl::Weight* w, std::uint64_t dst, std::size_t rows) {
        impl::Params gp;
        gp.set_u32(0, static_cast<std::uint32_t>(rows));
        gp.set_u32(1, w->blocks_per_row);
        gp.set_u32(2, static_cast<std::uint32_t>(tokens));
        return impl::run(s, impl::pso_matmul_q8(), gp, static_cast<unsigned>((rows + 7) / 8),
                         static_cast<unsigned>((tokens + 7) / 8), 1,
                         {{&w->buf, 0}, {&w->buf, w->scale_offset}, {&sc, h}}, {{&sc, dst}});
    };
    if (!gemm(wq, q, q_width) || !gemm(wk, k, kv_width) || !gemm(wv, v, kv_width)) return false;

    auto rope = [&](std::uint64_t src, std::uint64_t dst, std::size_t hs) {
        impl::Params rp;
        rp.set_u32(0, static_cast<std::uint32_t>(tokens));
        rp.set_u32(1, static_cast<std::uint32_t>(hs));
        rp.set_u32(2, static_cast<std::uint32_t>(head_dim));
        rp.set_u32(3, static_cast<std::uint32_t>(pairs));
        rp.set_u32(4, interleaved ? 1u : 0u);
        rp.set_u32(5, static_cast<std::uint32_t>(pairs));
        const std::uint64_t count = tokens * hs * head_dim;
        return impl::run(s, impl::pso_rope(), rp,
                         std::min<unsigned>(65535u, static_cast<unsigned>((count + 255) / 256)), 1,
                         1,
                         {{&sc, src}, {&sc, cos_off}, {&sc, sin_off}}, {{&sc, dst}});
    };
    if (!rope(q, qr, heads) || !rope(k, kr, kv_heads)) return false;
    (void)q_norm;
    (void)k_norm;

    const std::uint64_t stride = impl::kv_stride(s);
    for (std::size_t t = 0; t < tokens; ++t) {
        impl::Params kp;
        kp.set_u32(0, static_cast<std::uint32_t>(kv_heads));
        kp.set_u32(1, static_cast<std::uint32_t>(head_dim));
        kp.set_u32(2, static_cast<std::uint32_t>(s.kv_context));
        kp.set_u32(3, static_cast<std::uint32_t>(start_pos + t));
        const std::uint64_t count = kv_heads * head_dim;
        if (!impl::run(s, impl::pso_kv_store(), kp,
                       std::min<unsigned>(65535u, static_cast<unsigned>((count + 255) / 256)), 1, 1,
                       {{&sc, kr + t * kv_width * f}, {&sc, v + t * kv_width * f}},
                       {{&s.slots[impl::kKvK], layer * stride},
                        {&s.slots[impl::kKvV], layer * stride}}))
            return false;
    }

    const float scale = 1.0f / std::sqrt(static_cast<float>(head_dim));
    impl::Params ap;
    ap.set_u32(0, static_cast<std::uint32_t>(heads));
    ap.set_u32(1, static_cast<std::uint32_t>(kv_heads));
    ap.set_u32(2, static_cast<std::uint32_t>(head_dim));
    ap.set_u32(3, static_cast<std::uint32_t>(start_pos));
    ap.set_u32(4, 0);
    ap.set_f32(5, scale);
    ap.set_u32(6, static_cast<std::uint32_t>(s.kv_context));
    ap.set_u32(7, static_cast<std::uint32_t>(heads / std::max<std::size_t>(kv_heads, 1)));
    if (!impl::run(s, impl::pso_attention(), ap, static_cast<unsigned>(heads),
                   static_cast<unsigned>(tokens), 1,
                   {{&sc, qr}, {&s.slots[impl::kKvK], layer * stride},
                    {&s.slots[impl::kKvV], layer * stride}},
                   {{&s.slots[impl::kQ], 0}}))
        return false;

    if (ffn) {
        if (!core.flush()) return false;
        return impl::ffn_prefill_entry(s, ffn->attn_output_w, ffn->gate_w, ffn->up_w,
                                       ffn->down_w, ffn->norm_weight, ffn->x, nullptr,
                                       ffn->out, tokens, hidden, q_width, ffn->ffn_rows,
                                       epsilon, true);
    }
    return core.flush();
}

bool prefill_x_finite() noexcept { return impl::state().prefill_finite; }

bool prefill_residual_invalidate() noexcept {
    impl::state().residual_resident = false;
    return true;
}

bool prefill_batch_begin() noexcept {
    // Cross-layer submission batching needs every stage to keep its result on the
    // device. The current runtime still reads activations back between layers, so
    // the mode is not offered rather than pretending to batch nothing.
    return false;
}

bool prefill_batch_flush() noexcept {
    auto& s = impl::state();
    std::lock_guard<std::mutex> lock(s.mu);
    return dx::Core::get().flush();
}

}  // namespace zen::d3d12
