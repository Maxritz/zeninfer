#pragma once
#include "zen/gguf.h"
#include "zen/quant.h"
#include "zen/runtime_types.h"
#include <memory>
#include <atomic>
#include <mutex>
#include <unordered_set>
#include <unordered_map>
#include "zen/expert_cache.h"
#include "zen/tokenizer.h"
#include <cstdint>
#include <filesystem>
#include <functional>
#include <string>
#include <unordered_map>
#include <vector>

namespace zen::runtime {
class MappedFile;
class DenseTransformerRuntime {
public:
    ~DenseTransformerRuntime();
    bool load(const std::filesystem::path& path, std::string* error=nullptr);
    bool loaded() const noexcept { return loaded_; }
    bool tokenizer_available() const noexcept { return tokenizer_loaded_; }
    const RuntimeConfig& config() const noexcept { return config_; }
    const std::string& architecture_name() const noexcept { return architecture_name_; }
    const std::string& chat_template() const noexcept { return chat_template_; }
    bool generate(const std::vector<std::uint32_t>& prompt, std::uint32_t max_new_tokens,
                  Generation& result, std::string* error=nullptr,
                  const std::function<void(const std::vector<std::uint32_t>&)>& on_tokens={},
                  const GenerationOptions& options={}, const std::atomic<bool>* cancelled=nullptr) const;
    // Silent one-shot prefill+decode that pays the backend's one-time residency
    // costs (host->device weight upload, quant repack, heap/PSO creation) at load
    // time instead of inside the caller's first generate(), where they used to be
    // charged to prefill. Leaves no prefix/KV state behind. Idempotent; failure is
    // reported as success because a missing warm pass only costs latency.
    // ZEN_WARMUP=0 opts out.
    bool warm(std::string* error=nullptr) const;
    bool generate_speculative(const std::vector<std::uint32_t>& prompt, std::uint32_t max_new, const DenseTransformerRuntime& draft, std::uint32_t draft_tokens, Generation& result, std::string* error=nullptr, const std::function<void(const std::vector<std::uint32_t>&)>& on_tokens={}, const GenerationOptions& options={}, const std::atomic<bool>* cancelled=nullptr) const;
    bool tokenize(const std::string& text, std::vector<std::uint32_t>& ids) const;
    bool detokenize(const std::vector<std::uint32_t>& ids, std::string& text) const;
    bool generate_text(const std::string& prompt, std::uint32_t max_new_tokens,
                       Generation& result, std::string& text, std::string* error=nullptr,
                       const std::function<void(const std::string&)>& on_text={},
                       const GenerationOptions& options={}, const std::atomic<bool>* cancelled=nullptr) const;

    // Additional methods for pipeline support
    bool layer_is_recurrent(std::uint32_t layer) const noexcept;
    bool hadamard_folded(const char* suffix, std::size_t layer) const noexcept;
    bool forward_q35_batch(const std::vector<std::uint32_t>& tokens,
                           std::vector<std::vector<float>>& kc,
                           std::vector<std::vector<float>>& vc,
                           std::vector<std::vector<float>>& convc,
                           std::vector<std::vector<float>>& ssmc,
                           std::vector<float>& logits,
                           std::uint32_t start_pos = 0) const;
    bool forward_q35_token(std::uint32_t token, std::uint32_t position,
                           std::vector<std::vector<float>>& kc,
                           std::vector<std::vector<float>>& vc,
                           std::vector<std::vector<float>>& convc,
                           std::vector<std::vector<float>>& ssmc,
                           std::vector<float>& logits) const;
    bool forward_batch(const std::vector<std::uint32_t>& tokens,
                       std::vector<std::vector<float>>& kc,
                       std::vector<std::vector<float>>& vc,
                       std::vector<float>& logits,
                       std::uint32_t start_pos = 0,
                       std::size_t tail_count = 1,
                       std::vector<float>* tail_logits = nullptr,
                       std::vector<std::vector<float>>* nem_conv = nullptr,
                       std::vector<std::vector<float>>* nem_state = nullptr) const;
    // Prompt prefill as chained forward_batch calls small enough to keep the GPU
    // attention path; `who` only labels the chunk trace (nullptr -> "model").
    bool prefill_chunked(const std::vector<std::uint32_t>& prompt,
                         std::vector<std::vector<float>>& kc,
                         std::vector<std::vector<float>>& vc,
                         std::vector<float>& logits,
                         const char* who = nullptr,
                         std::vector<std::vector<float>>* nem_conv = nullptr,
                         std::vector<std::vector<float>>* nem_state = nullptr) const;
    bool forward(std::uint32_t token, std::uint32_t pos,
                 std::vector<std::vector<float>>& kc,
                 std::vector<std::vector<float>>& vc,
                 std::vector<float>& logits,
                 std::vector<std::vector<float>>* nem_conv = nullptr,
                 std::vector<std::vector<float>>* nem_state = nullptr) const;

public:
    struct Tensor { 
        std::vector<std::uint64_t> dims; 
        std::vector<float> values; 
        const std::uint8_t* raw{}; 
        std::size_t elements{}; 
        std::size_t raw_bytes{};  // Added for raw byte size
        std::string name; 
        const zen::quant::Format* format{}; 
        // Bytes the runtime owns for this tensor, when its K-quant weights were
        // repacked to Q8_0 at load; `raw` then points here instead of into the mmap.
        // Shared so a copied Tensor keeps the buffer alive.
        std::shared_ptr<std::vector<std::uint8_t>> owned;
    };
    
    struct Hadamard {
        std::uint32_t block_size{};
        bool tied_output{};
        bool gdn_v_grouped{};
        std::vector<float> rot;
        std::unordered_map<std::size_t, std::vector<float>> signs;
        std::unordered_set<std::string> folded_names;
        void transform(float* x, std::size_t width, std::vector<float>& scratch) const;
        void unrotate(float* x, std::size_t width, std::vector<float>& scratch) const;
    };

    // Scratch shared by every prefill_chunked() call. Each buffer is written before
    // it is read (embedding -> x, GEMM -> q/k/v, attention -> att, SiLU -> ffn), so
    // nothing depends on it starting zeroed. Keeping them alive removes an
    // allocate-and-zero of ~19 MB per call at T=128, which measured 9.6 ms of a
    // 29.5 ms prefill_chunked(). Same single-instance assumption as kc/vc above: one
    // runtime drives one device queue, so a second concurrent caller of the same
    // instance is already unsupported.
    struct PrefillScratch {
        std::vector<float> x, norm, q, k, v, att, tmp, gate, up, ffn;
        std::size_t tokens{};
        // resize() only when the token count changes; every other length derives
        // from it, and resize down does not release the capacity.
        void resize(std::size_t T, std::size_t E, std::size_t QW, std::size_t KW, std::size_t F);
    };

    struct PrefixCache {
        std::vector<std::uint32_t> tokens;
        std::uint64_t sha256[4]{};  // SHA-NI hash of prompt tokens for fast prefix-cache rejection
        std::vector<std::vector<float>> key;
        std::vector<std::vector<float>> value;
        std::vector<float> logits;
        std::vector<std::vector<float>> conv;
        std::vector<std::vector<float>> ssm;
    };

    // Member variables
    std::shared_ptr<MappedFile> mapping_;
    const std::uint8_t* data_{};
    std::size_t size_{};
    RuntimeConfig config_;
    bool loaded_{false};
    bool tokenizer_loaded_{false};
    std::string architecture_name_;
    std::string chat_template_;
    std::vector<std::vector<float>> kc, vc, attn;
    mutable PrefillScratch prefill_scratch_;
    std::vector<std::vector<std::vector<float>>> k_cache, v_cache;
    std::vector<std::vector<float>> attn_norm_weights, ffn_norm_weights;
    std::vector<const std::uint8_t*> attn_q_weights, attn_k_weights, attn_v_weights, attn_output_weights;
    std::vector<const std::uint8_t*> ffn_gate_weights, ffn_up_weights, ffn_down_weights;
    std::vector<const float*> attn_q_weights_fp, attn_k_weights_fp, attn_v_weights_fp, attn_output_weights_fp;
    std::vector<const float*> attn_norm_weights_fp, ffn_norm_weights_fp;
    std::vector<float> cos_cache, sin_cache;
    std::unordered_map<std::string, Tensor> tensors_;
    Hadamard hadamard_;
    mutable std::mutex prefix_cache_mutex_;
    mutable std::shared_ptr<PrefixCache> prefix_cache_;
    std::filesystem::path path_;
    zen::tokenizer::ModelTokenizer tokenizer_;
    bool prefetch_enabled_{false};
    // Expert streaming for MoE decode (ZEN_EXPERT_CACHE). The ring holds copies of
    // routed experts' gate/up/down rows so the next token's routing can be loaded
    // ahead of the matvecs and a working set larger than RAM stays under our own
    // eviction policy instead of the OS page cache's. Empty for dense models or
    // when the switch is off, which leaves the decode path on raw mmap pointers.
    std::unique_ptr<zen::expert::Cache> expert_cache_;
    std::unique_ptr<zen::expert::Predictor> expert_predictor_;
    std::size_t expert_slot_bytes_{};
    // Quantised host KV (ZEN_KV_QUANT=turbo3). During decode the plain attention
    // path stores each (layer, position, kv head) row as a 3-bit TurboQuant row
    // instead of D floats, and reads it back through the same basis. The f32
    // arrays the prefill filled are packed once and then released, so a long
    // prompt costs ~1/5 the host memory. Empty unless the switch is set and the
    // model uses the plain GQA geometry; every other geometry keeps f32 rows.
    // mutable because generate() is const and is where the switch is applied.
    mutable bool kv_turbo_{false};
    // Keys are 3-bit rows, values 4-bit rows, so the two rings have different
    // strides and every read has to pick the right one.
    mutable std::size_t kv_turbo_k_row_{};
    mutable std::size_t kv_turbo_v_row_{};
    mutable std::size_t kv_turbo_positions_{};
    mutable std::vector<std::vector<std::uint8_t>> kv_turbo_k_;
    mutable std::vector<std::vector<std::uint8_t>> kv_turbo_v_;
    mutable std::vector<float> kv_turbo_scratch_;
    // Packs the prompt rows out of the f32 cache, allocates the ring and releases
    // the f32 rows. Returns false (leaving f32 rows in place) when the model's
    // geometry is not the plain one this codec is wired for.
    bool kv_turbo_configure(std::vector<std::vector<float>>& kc,
                            std::vector<std::vector<float>>& vc,
                            std::size_t written, std::size_t positions) const;
    void kv_turbo_store(std::uint32_t layer, std::size_t pos, const float* k,
                        const float* v) const;
    // Attention for one layer over the packed ring (decode shape). Returns false
    // when the ring is not configured or a score/denominator is not finite.
    bool kv_turbo_attention(std::uint32_t layer, const float* q, float* att,
                            std::uint32_t pos, std::uint32_t first) const;
    
    // Member functions
    const Tensor* tensor(const std::string& n) const noexcept;
    // Mamba-2 SSM mixer for nemotron_h recurrent layers
    // (llama.cpp build_mamba2_layer / ggml_ssm_scan semantics).
    bool mamba2_forward(const std::string& prefix, const float* norm, float* x,
                        std::size_t T, std::vector<float>& conv_state,
                        std::vector<float>& ssm_state) const;
    // Nemotron-H MoE FFN (llama.cpp nemotron-h build_ffn_layer):
    // sigmoid routing, optional latent projection, gated experts with
    // relu_sq activation, shared expert.
    bool nemotron_moe_forward(const std::string& prefix, const float* norm, float* x,
                              std::size_t T) const;
    // Gemma4-MoE routed FFN (llama.cpp gemma4): softmax router on the
    // post-attention hidden state (divided by sqrt(E), scaled by
    // ffn_gate_inp.scale); fused gate_up_exps (gelu), down_exps, down scale.
    bool gemma_moe_forward(const std::string& prefix, const float* attn_out,
                           float* x, std::size_t T) const;
    void prefetch_layer(std::uint32_t layer) const noexcept;
    // Size and start the expert cache from the model's MoE shapes; a no-op unless
    // ZEN_EXPERT_CACHE is set and the model has routed experts.
    void configure_expert_cache();
    // Row byte counts and the total copy size of one expert (gate|up|down).
    // `width` is the expert hidden size (moe_ffn) and `E` the model width.
    bool expert_layout(const Tensor& g, const Tensor& u, const Tensor& d, std::size_t width,
                       std::size_t* rbg, std::size_t* rbu, std::size_t* rbd,
                       std::size_t* total) const;
    // A pinned ring slot for one expert, with pointers to its gate/up/down copies.
    // Invalid when the cache is off or the layer's shape differs from the one the
    // ring was sized for; the caller then reads the expert from the mmap.
    struct ExpertSlot {
        zen::expert::Lease lease;
        const std::uint8_t* gate{};
        const std::uint8_t* up{};
        const std::uint8_t* down{};
        bool valid() const noexcept { return gate != nullptr; }
    };
    ExpertSlot expert_slot(std::uint32_t layer, std::uint32_t expert, std::size_t width,
                           const Tensor& g, const Tensor& u, const Tensor& d) const;
    void expert_prefetch(std::uint32_t layer, std::uint32_t expert, std::size_t width,
                         const Tensor& g, const Tensor& u, const Tensor& d, double score) const;
    void hadamard_transform_input(float* x, std::size_t width, std::vector<float>& scratch) const;
    void hadamard_unrotate(float* x, std::size_t width, std::vector<float>& scratch) const;
};

using LlamaRuntime = DenseTransformerRuntime; // compatibility alias for the original public API.
}