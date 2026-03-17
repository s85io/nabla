#include <nabla/nabla.hpp>
#include <nabla/training.hpp>

#include <cstdio>
#include <chrono>
#include <random>
#include <string>
#include <vector>
#include <algorithm>
#include <limits>
#include <cmath>
#include <cassert>

using namespace nabla;


// ============================================================================
// GPT_ATTENTION — fused QKV causal self-attention (application-level op)
// ============================================================================

namespace {

template <scalar T, typename Shape, typename Alloc>
struct gpt_attention {
    using tensor_type = basic_tensor<T, Shape, Alloc>;

    tensor_type* input;       // [BS, C]
    tensor_type* c_attn_w;    // [3C, C] — fused QKV weights
    tensor_type* c_attn_b;    // [3C] or nullptr
    tensor_type* c_proj_w;    // [C, C] — output projection weights
    tensor_type* c_proj_b;    // [C] or nullptr
    tensor_type  result;      // [BS, C]

    size_t batch, seq_len, hidden, num_heads, head_dim;

    // Cache for backward
    tensor_type qkv;           // [BS, 3C]
    tensor_type attn_weights;  // [B*nh, T*T]
    tensor_type attn_output;   // [BS, C]

    gpt_attention(
        tensor_type& x,
        tensor_type& attn_w, tensor_type* attn_b,
        tensor_type& proj_w, tensor_type* proj_b,
        size_t b, size_t s, size_t h, size_t nh)
        : input(&x), c_attn_w(&attn_w), c_attn_b(attn_b)
        , c_proj_w(&proj_w), c_proj_b(proj_b)
        , result(dynamic_shape{{b * s, h}})
        , batch(b), seq_len(s), hidden(h), num_heads(nh)
        , head_dim(h / nh)
        , qkv(dynamic_shape{{b * s, 3 * h}})
        , attn_weights(dynamic_shape{{b * nh, s * s}})
        , attn_output(dynamic_shape{{b * s, h}})
    {}

    tensor_type forward() {
        size_t BS = batch * seq_len;
        size_t C = hidden;
        size_t C3 = 3 * C;

        // 1. QKV projection: [BS, C] @ [3C, C]^T + bias -> [BS, 3C]
        _linear(input->data(), c_attn_w->data(), qkv.data(), BS, C, C3);
        if (c_attn_b) {
            auto qd = qkv.data();
            auto bd = c_attn_b->data();
            for (size_t i = 0; i < BS; ++i)
                for (size_t j = 0; j < C3; ++j)
                    qd[i * C3 + j] += bd[j];
        }

        // 2. Compute attention scores: Q·K^T / sqrt(d) with causal mask
        T scale = T{1} / std::sqrt(static_cast<T>(head_dim));
        auto qkv_d = qkv.data();
        auto aw = attn_weights.data();

        for (size_t b = 0; b < batch; ++b) {
            for (size_t h = 0; h < num_heads; ++h) {
                for (size_t i = 0; i < seq_len; ++i) {
                    for (size_t j = 0; j < seq_len; ++j) {
                        if (j > i) {
                            aw[(b * num_heads + h) * seq_len * seq_len
                               + i * seq_len + j] =
                                -std::numeric_limits<T>::infinity();
                            continue;
                        }
                        T dot = T{0};
                        for (size_t d = 0; d < head_dim; ++d) {
                            T q = qkv_d[(b * seq_len + i) * C3
                                        + h * head_dim + d];
                            T k = qkv_d[(b * seq_len + j) * C3
                                        + C + h * head_dim + d];
                            dot += q * k;
                        }
                        aw[(b * num_heads + h) * seq_len * seq_len
                           + i * seq_len + j] = dot * scale;
                    }
                }
            }
        }

        // 3. Softmax over last dim
        for (size_t bh = 0; bh < batch * num_heads; ++bh) {
            for (size_t i = 0; i < seq_len; ++i) {
                size_t offset = bh * seq_len * seq_len + i * seq_len;
                T row_max = -std::numeric_limits<T>::infinity();
                for (size_t j = 0; j < seq_len; ++j)
                    row_max = std::max(row_max, aw[offset + j]);
                T sum_exp = T{0};
                for (size_t j = 0; j < seq_len; ++j) {
                    aw[offset + j] = std::exp(aw[offset + j] - row_max);
                    sum_exp += aw[offset + j];
                }
                for (size_t j = 0; j < seq_len; ++j)
                    aw[offset + j] /= sum_exp;
            }
        }

        // 4. Weighted sum: attn_weights @ V -> [BS, C]
        auto ao = attn_output.data();
        std::fill_n(ao, BS * C, T{0});

        for (size_t b = 0; b < batch; ++b) {
            for (size_t h = 0; h < num_heads; ++h) {
                for (size_t i = 0; i < seq_len; ++i) {
                    for (size_t j = 0; j < seq_len; ++j) {
                        T w = aw[(b * num_heads + h) * seq_len * seq_len
                                 + i * seq_len + j];
                        for (size_t d = 0; d < head_dim; ++d) {
                            size_t o_idx = (b * seq_len + i) * C
                                           + h * head_dim + d;
                            T v = qkv_d[(b * seq_len + j) * C3
                                        + 2 * C + h * head_dim + d];
                            ao[o_idx] += w * v;
                        }
                    }
                }
            }
        }

        // 5. Output projection: [BS, C] @ [C, C]^T + bias
        _linear(ao, c_proj_w->data(), result.data(), BS, C, C);
        if (c_proj_b) {
            auto rd = result.data();
            auto bd = c_proj_b->data();
            for (size_t i = 0; i < BS; ++i)
                for (size_t j = 0; j < C; ++j)
                    rd[i * C + j] += bd[j];
        }

        return result;
    }

    void backward(const tensor_type& grad_output) {
        size_t BS = batch * seq_len;
        size_t C = hidden;
        size_t C3 = 3 * C;
        auto go = grad_output.data();

        // 5' backward through output projection
        std::vector<T> d_ao(BS * C, T{0});
        {
            auto wo = c_proj_w->data();
            for (size_t i = 0; i < BS; ++i)
                for (size_t j = 0; j < C; ++j) {
                    T sum = T{0};
                    for (size_t k = 0; k < C; ++k)
                        sum += go[i * C + k] * wo[k * C + j];
                    d_ao[i * C + j] = sum;
                }
        }
        if (c_proj_w->requires_grad()) {
            auto gwo = c_proj_w->grad_data();
            auto ao = attn_output.data();
            for (size_t o = 0; o < C; ++o)
                for (size_t i_feat = 0; i_feat < C; ++i_feat) {
                    T sum = T{0};
                    for (size_t b_idx = 0; b_idx < BS; ++b_idx)
                        sum += go[b_idx * C + o] * ao[b_idx * C + i_feat];
                    gwo[o * C + i_feat] += sum;
                }
        }
        if (c_proj_b && c_proj_b->requires_grad()) {
            auto gb = c_proj_b->grad_data();
            for (size_t o = 0; o < C; ++o) {
                T sum = T{0};
                for (size_t b_idx = 0; b_idx < BS; ++b_idx)
                    sum += go[b_idx * C + o];
                gb[o] += sum;
            }
        }

        // 4' backward through weighted sum: attn_weights @ V
        auto aw = attn_weights.data();
        auto qkv_d = qkv.data();
        std::vector<T> d_weights(batch * num_heads * seq_len * seq_len, T{0});
        std::vector<T> d_V(BS * C, T{0});

        for (size_t b = 0; b < batch; ++b) {
            for (size_t h = 0; h < num_heads; ++h) {
                for (size_t i = 0; i < seq_len; ++i) {
                    for (size_t j = 0; j < seq_len; ++j) {
                        T dw = T{0};
                        for (size_t d = 0; d < head_dim; ++d) {
                            size_t o_idx = (b * seq_len + i) * C
                                           + h * head_dim + d;
                            size_t v_idx = (b * seq_len + j) * C3
                                           + 2 * C + h * head_dim + d;
                            dw += d_ao[o_idx] * qkv_d[v_idx];
                            d_V[(b * seq_len + j) * C + h * head_dim + d] +=
                                aw[(b * num_heads + h) * seq_len * seq_len
                                   + i * seq_len + j] * d_ao[o_idx];
                        }
                        d_weights[(b * num_heads + h) * seq_len * seq_len
                                  + i * seq_len + j] = dw;
                    }
                }
            }
        }

        // 3' backward through softmax
        std::vector<T> d_scores(batch * num_heads * seq_len * seq_len, T{0});
        for (size_t bh = 0; bh < batch * num_heads; ++bh) {
            for (size_t i = 0; i < seq_len; ++i) {
                size_t offset = bh * seq_len * seq_len + i * seq_len;
                T dot = T{0};
                for (size_t j = 0; j < seq_len; ++j)
                    dot += d_weights[offset + j] * aw[offset + j];
                for (size_t j = 0; j < seq_len; ++j)
                    d_scores[offset + j] = aw[offset + j]
                                           * (d_weights[offset + j] - dot);
            }
        }

        // 2' backward through QK^T / sqrt(d)
        T scale = T{1} / std::sqrt(static_cast<T>(head_dim));
        std::vector<T> d_Q(BS * C, T{0});
        std::vector<T> d_K(BS * C, T{0});

        for (size_t b = 0; b < batch; ++b) {
            for (size_t h = 0; h < num_heads; ++h) {
                for (size_t i = 0; i < seq_len; ++i) {
                    for (size_t j = 0; j < seq_len; ++j) {
                        T ds = d_scores[(b * num_heads + h) * seq_len * seq_len
                                        + i * seq_len + j] * scale;
                        for (size_t d = 0; d < head_dim; ++d) {
                            size_t q_idx = (b * seq_len + i) * C
                                           + h * head_dim + d;
                            size_t k_idx = (b * seq_len + j) * C
                                           + h * head_dim + d;
                            // Q is at qkv[:, 0:C], K at qkv[:, C:2C]
                            T q_val = qkv_d[(b * seq_len + i) * C3
                                            + h * head_dim + d];
                            T k_val = qkv_d[(b * seq_len + j) * C3
                                            + C + h * head_dim + d];
                            d_Q[q_idx] += ds * k_val;
                            d_K[k_idx] += ds * q_val;
                        }
                    }
                }
            }
        }

        // 1' backward: concatenate d_Q, d_K, d_V -> d_qkv [BS, 3C]
        std::vector<T> d_qkv(BS * C3, T{0});
        for (size_t i = 0; i < BS; ++i) {
            for (size_t j = 0; j < C; ++j) {
                d_qkv[i * C3 + j]         += d_Q[i * C + j];
                d_qkv[i * C3 + C + j]     += d_K[i * C + j];
                d_qkv[i * C3 + 2 * C + j] += d_V[i * C + j];
            }
        }

        // backward through QKV bias
        if (c_attn_b && c_attn_b->requires_grad()) {
            auto gb = c_attn_b->grad_data();
            for (size_t o = 0; o < C3; ++o) {
                T sum = T{0};
                for (size_t b_idx = 0; b_idx < BS; ++b_idx)
                    sum += d_qkv[b_idx * C3 + o];
                gb[o] += sum;
            }
        }

        // backward through QKV projection: d_input, grad c_attn_w
        if (input->requires_grad()) {
            auto gx = input->grad_data();
            auto wq = c_attn_w->data();
            for (size_t i = 0; i < BS; ++i)
                for (size_t j = 0; j < C; ++j) {
                    T sum = T{0};
                    for (size_t k = 0; k < C3; ++k)
                        sum += d_qkv[i * C3 + k] * wq[k * C + j];
                    gx[i * C + j] += sum;
                }
        }

        if (c_attn_w->requires_grad()) {
            auto gw = c_attn_w->grad_data();
            auto xi = input->data();
            for (size_t o = 0; o < C3; ++o)
                for (size_t i_feat = 0; i_feat < C; ++i_feat) {
                    T sum = T{0};
                    for (size_t b_idx = 0; b_idx < BS; ++b_idx)
                        sum += d_qkv[b_idx * C3 + o]
                               * xi[b_idx * C + i_feat];
                    gw[o * C + i_feat] += sum;
                }
        }
    }

    auto operands() const {
        return std::vector<tensor_type*>{
            input, c_attn_w, c_attn_b, c_proj_w, c_proj_b
        };
    }

private:
    static void _linear(const T* x, const T* W, T* y,
                         size_t M, size_t K, size_t N) {
        for (size_t i = 0; i < M; ++i)
            for (size_t j = 0; j < N; ++j) {
                T sum = T{0};
                for (size_t k = 0; k < K; ++k)
                    sum += x[i * K + k] * W[j * K + k];
                y[i * N + j] = sum;
            }
    }
};

template <typename ExecPolicy, scalar T, typename S, typename A>
    requires execution_policy<ExecPolicy>
basic_tensor<T, S, A> gpt_attention_forward(ExecPolicy /*policy*/,
                                              basic_tensor<T, S, A>& x,
                                              basic_tensor<T, S, A>& c_attn_w,
                                              basic_tensor<T, S, A>* c_attn_b,
                                              basic_tensor<T, S, A>& c_proj_w,
                                              basic_tensor<T, S, A>* c_proj_b,
                                              size_t B, size_t T_seq,
                                              size_t hidden, size_t num_heads) {
    using tensor_t = basic_tensor<T, S, A>;
    using op_t = gpt_attention<T, S, A>;

    auto op = op_t(x, c_attn_w, c_attn_b, c_proj_w, c_proj_b,
                   B, T_seq, hidden, num_heads);
    auto result = op.forward();

    bool needs_grad = x.requires_grad()
                   || c_attn_w.requires_grad()
                   || (c_attn_b && c_attn_b->requires_grad())
                   || c_proj_w.requires_grad()
                   || (c_proj_b && c_proj_b->requires_grad());
    if (needs_grad) {
        result.set_requires_grad(true);
        result.set_creator(
            std::make_shared<tape_node<op_t, tensor_t>>(std::move(op))
        );
    }
    return result;
}

template <scalar T, typename S, typename A>
basic_tensor<T, S, A> gpt_attention_forward(basic_tensor<T, S, A>& x,
                                              basic_tensor<T, S, A>& c_attn_w,
                                              basic_tensor<T, S, A>* c_attn_b,
                                              basic_tensor<T, S, A>& c_proj_w,
                                              basic_tensor<T, S, A>* c_proj_b,
                                              size_t B, size_t T_seq,
                                              size_t hidden, size_t num_heads) {
    return gpt_attention_forward(execution::seq, x, c_attn_w, c_attn_b,
                                 c_proj_w, c_proj_b, B, T_seq, hidden, num_heads);
}

} // anonymous namespace


// ============================================================================
// CONFIG
// ============================================================================

struct gpt_config {
    size_t vocab_size  = 65;
    size_t block_size  = 256;
    size_t n_layer     = 6;
    size_t n_head      = 6;
    size_t n_embd      = 384;
    float  dropout_p   = 0.0f;
    bool   bias        = false;
};


// ============================================================================
// CAUSAL SELF-ATTENTION
// ============================================================================

struct causal_self_attention {
    tensor c_attn_weight;
    tensor c_attn_bias;
    tensor c_proj_weight;
    tensor c_proj_bias;

    size_t n_head;
    size_t n_embd;
    float  dropout_p;
    bool   use_bias;

    // Intermediate activations (kept alive for autograd backward)
    tensor attn_result;
    tensor drop_result;

    causal_self_attention() = default;

    causal_self_attention(const gpt_config& cfg)
        : c_attn_weight(dynamic_shape{{3 * cfg.n_embd, cfg.n_embd}})
        , c_attn_bias(dynamic_shape{{3 * cfg.n_embd}})
        , c_proj_weight(dynamic_shape{{cfg.n_embd, cfg.n_embd}})
        , c_proj_bias(dynamic_shape{{cfg.n_embd}})
        , n_head(cfg.n_head)
        , n_embd(cfg.n_embd)
        , dropout_p(cfg.dropout_p)
        , use_bias(cfg.bias)
    {
        c_attn_weight.set_requires_grad(true);
        c_proj_weight.set_requires_grad(true);
        if (use_bias) {
            c_attn_bias.set_requires_grad(true);
            c_proj_bias.set_requires_grad(true);
        }
    }

    tensor& forward(tensor& x, size_t B, size_t T, bool training, uint64_t seed) {
        attn_result = gpt_attention_forward(
            x, c_attn_weight,
            use_bias ? &c_attn_bias : nullptr,
            c_proj_weight,
            use_bias ? &c_proj_bias : nullptr,
            B, T, n_embd, n_head);

        if (dropout_p > 0.0f) {
            drop_result = dropout_forward(attn_result, dropout_p, training, seed);
            return drop_result;
        }
        return attn_result;
    }

    std::vector<tensor*> parameters() {
        std::vector<tensor*> params = {&c_attn_weight, &c_proj_weight};
        if (use_bias) {
            params.push_back(&c_attn_bias);
            params.push_back(&c_proj_bias);
        }
        return params;
    }
};


// ============================================================================
// MLP
// ============================================================================

struct mlp {
    tensor c_fc_weight;
    tensor c_fc_bias;
    tensor c_proj_weight;
    tensor c_proj_bias;

    size_t n_embd;
    float  dropout_p;
    bool   use_bias;

    // Intermediate activations
    tensor fc_result;
    tensor gelu_result;
    tensor proj_result;
    tensor drop_result;

    mlp() = default;

    mlp(const gpt_config& cfg)
        : c_fc_weight(dynamic_shape{{4 * cfg.n_embd, cfg.n_embd}})
        , c_fc_bias(dynamic_shape{{4 * cfg.n_embd}})
        , c_proj_weight(dynamic_shape{{cfg.n_embd, 4 * cfg.n_embd}})
        , c_proj_bias(dynamic_shape{{cfg.n_embd}})
        , n_embd(cfg.n_embd)
        , dropout_p(cfg.dropout_p)
        , use_bias(cfg.bias)
    {
        c_fc_weight.set_requires_grad(true);
        c_proj_weight.set_requires_grad(true);
        if (use_bias) {
            c_fc_bias.set_requires_grad(true);
            c_proj_bias.set_requires_grad(true);
        }
    }

    tensor& forward(tensor& x, size_t BT, bool training, uint64_t seed) {
        size_t C = n_embd;

        fc_result = linear_forward(x, c_fc_weight,
                                    use_bias ? &c_fc_bias : nullptr,
                                    BT, C, 4 * C);
        gelu_result = gelu_forward(fc_result);

        proj_result = linear_forward(gelu_result, c_proj_weight,
                                      use_bias ? &c_proj_bias : nullptr,
                                      BT, 4 * C, C);

        if (dropout_p > 0.0f) {
            drop_result = dropout_forward(proj_result, dropout_p, training, seed);
            return drop_result;
        }
        return proj_result;
    }

    std::vector<tensor*> parameters() {
        std::vector<tensor*> params = {&c_fc_weight, &c_proj_weight};
        if (use_bias) {
            params.push_back(&c_fc_bias);
            params.push_back(&c_proj_bias);
        }
        return params;
    }
};


// ============================================================================
// TRANSFORMER BLOCK
// ============================================================================

struct transformer_block {
    tensor ln1_weight;
    tensor ln1_bias;
    tensor ln2_weight;
    tensor ln2_bias;

    causal_self_attention attn;
    mlp                   ffn;

    size_t n_embd;
    bool   use_bias;

    // Intermediate activations
    tensor ln1_result;
    tensor residual1;
    tensor ln2_result;
    tensor residual2;

    transformer_block() = default;

    transformer_block(const gpt_config& cfg)
        : ln1_weight(dynamic_shape{{cfg.n_embd}})
        , ln1_bias(dynamic_shape{{cfg.n_embd}})
        , ln2_weight(dynamic_shape{{cfg.n_embd}})
        , ln2_bias(dynamic_shape{{cfg.n_embd}})
        , attn(cfg)
        , ffn(cfg)
        , n_embd(cfg.n_embd)
        , use_bias(cfg.bias)
    {
        for (size_t i = 0; i < cfg.n_embd; ++i) {
            ln1_weight[i] = 1.0f;
            ln2_weight[i] = 1.0f;
        }
        ln1_weight.set_requires_grad(true);
        ln2_weight.set_requires_grad(true);
        if (use_bias) {
            ln1_bias.set_requires_grad(true);
            ln2_bias.set_requires_grad(true);
        }
    }

    tensor& forward(tensor& x, size_t B, size_t T, bool training, uint64_t seed) {
        size_t BT = B * T;
        size_t C = n_embd;

        ln1_result = layer_norm_forward(x, ln1_weight,
                                         use_bias ? &ln1_bias : nullptr,
                                         BT, C);
        auto& attn_out = attn.forward(ln1_result, B, T, training, seed);
        residual1 = add_forward(x, attn_out);

        ln2_result = layer_norm_forward(residual1, ln2_weight,
                                         use_bias ? &ln2_bias : nullptr,
                                         BT, C);
        auto& ffn_out = ffn.forward(ln2_result, BT, training, seed + 100);
        residual2 = add_forward(residual1, ffn_out);
        return residual2;
    }

    std::vector<tensor*> parameters() {
        std::vector<tensor*> params = {&ln1_weight, &ln2_weight};
        if (use_bias) {
            params.push_back(&ln1_bias);
            params.push_back(&ln2_bias);
        }
        for (auto* p : attn.parameters()) params.push_back(p);
        for (auto* p : ffn.parameters()) params.push_back(p);
        return params;
    }
};


// ============================================================================
// GPT MODEL
// ============================================================================

struct gpt {
    gpt_config cfg;

    tensor wte;
    tensor wpe;
    tensor ln_f_weight;
    tensor ln_f_bias;

    std::vector<transformer_block> blocks;

    // Intermediate activations
    tensor tok_emb;
    tensor pos_emb;
    tensor emb_sum;
    tensor emb_drop;
    tensor ln_f_result;
    tensor logits;

    gpt() = default;

    explicit gpt(const gpt_config& c)
        : cfg(c)
        , wte(dynamic_shape{{c.vocab_size, c.n_embd}})
        , wpe(dynamic_shape{{c.block_size, c.n_embd}})
        , ln_f_weight(dynamic_shape{{c.n_embd}})
        , ln_f_bias(dynamic_shape{{c.n_embd}})
    {
        wte.set_requires_grad(true);
        wpe.set_requires_grad(true);

        for (size_t i = 0; i < c.n_embd; ++i)
            ln_f_weight[i] = 1.0f;
        ln_f_weight.set_requires_grad(true);
        if (c.bias) ln_f_bias.set_requires_grad(true);

        blocks.reserve(c.n_layer);
        for (size_t i = 0; i < c.n_layer; ++i)
            blocks.emplace_back(c);
    }

    tensor& forward(const std::vector<int>& tokens, size_t B, size_t T,
                    bool training, uint64_t iter_seed) {
        size_t C = cfg.n_embd;
        size_t BT = B * T;

        tok_emb = embedding_forward(wte, tokens, C);

        std::vector<int> positions(BT);
        for (size_t b = 0; b < B; ++b)
            for (size_t t = 0; t < T; ++t)
                positions[b * T + t] = static_cast<int>(t);

        pos_emb = embedding_forward(wpe, positions, C);
        emb_sum = add_forward(tok_emb, pos_emb);

        tensor* x = &emb_sum;
        if (cfg.dropout_p > 0.0f) {
            emb_drop = dropout_forward(emb_sum, cfg.dropout_p, training, iter_seed);
            x = &emb_drop;
        }

        for (size_t i = 0; i < blocks.size(); ++i) {
            x = &blocks[i].forward(*x, B, T, training,
                                    iter_seed * 1000 + i * 10);
        }

        ln_f_result = layer_norm_forward(*x, ln_f_weight,
                                          cfg.bias ? &ln_f_bias : nullptr,
                                          BT, C);

        logits = linear_forward(ln_f_result, wte,
                                 static_cast<tensor*>(nullptr),
                                 BT, C, cfg.vocab_size);

        return logits;
    }

    void init_weights(uint64_t seed) {
        std::mt19937 rng(seed);
        std::normal_distribution<float> dist(0.0f, 0.02f);

        auto fill_normal = [&](tensor& t) {
            for (size_t i = 0; i < t.total_size(); ++i)
                t[i] = dist(rng);
        };

        auto fill_zero = [](tensor& t) {
            for (size_t i = 0; i < t.total_size(); ++i)
                t[i] = 0.0f;
        };

        fill_normal(wte);
        fill_normal(wpe);

        float residual_scale = 1.0f / std::sqrt(2.0f * static_cast<float>(cfg.n_layer));

        for (auto& block : blocks) {
            fill_normal(block.attn.c_attn_weight);
            fill_normal(block.attn.c_proj_weight);
            for (size_t i = 0; i < block.attn.c_proj_weight.total_size(); ++i)
                block.attn.c_proj_weight[i] *= residual_scale;

            if (cfg.bias) {
                fill_zero(block.attn.c_attn_bias);
                fill_zero(block.attn.c_proj_bias);
            }

            fill_normal(block.ffn.c_fc_weight);
            fill_normal(block.ffn.c_proj_weight);
            for (size_t i = 0; i < block.ffn.c_proj_weight.total_size(); ++i)
                block.ffn.c_proj_weight[i] *= residual_scale;

            if (cfg.bias) {
                fill_zero(block.ffn.c_fc_bias);
                fill_zero(block.ffn.c_proj_bias);
            }
        }
    }

    std::vector<tensor*> parameters() {
        std::vector<tensor*> params = {&wte, &wpe, &ln_f_weight};
        if (cfg.bias) params.push_back(&ln_f_bias);
        for (auto& block : blocks)
            for (auto* p : block.parameters())
                params.push_back(p);
        return params;
    }

    size_t param_count() const {
        size_t total = wte.total_size() + wpe.total_size() + ln_f_weight.total_size();
        if (cfg.bias) total += ln_f_bias.total_size();
        for (const auto& block : blocks) {
            total += block.attn.c_attn_weight.total_size();
            total += block.attn.c_proj_weight.total_size();
            total += block.ffn.c_fc_weight.total_size();
            total += block.ffn.c_proj_weight.total_size();
            total += block.ln1_weight.total_size();
            total += block.ln2_weight.total_size();
            if (cfg.bias) {
                total += block.attn.c_attn_bias.total_size();
                total += block.attn.c_proj_bias.total_size();
                total += block.ffn.c_fc_bias.total_size();
                total += block.ffn.c_proj_bias.total_size();
                total += block.ln1_bias.total_size();
                total += block.ln2_bias.total_size();
            }
        }
        return total;
    }

    std::vector<int> generate(const std::vector<int>& prompt,
                              size_t max_new_tokens,
                              float temperature = 1.0f,
                              size_t top_k = 0,
                              uint64_t seed = 42) {
        std::mt19937 rng(seed);
        std::vector<int> tokens = prompt;

        for (size_t step = 0; step < max_new_tokens; ++step) {
            size_t T = std::min(tokens.size(), cfg.block_size);
            std::vector<int> context(tokens.end() - T, tokens.end());

            auto& step_logits = forward(context, 1, T, false, 0);

            size_t V = cfg.vocab_size;
            size_t offset = (T - 1) * V;

            std::vector<float> last_logits(V);
            for (size_t i = 0; i < V; ++i)
                last_logits[i] = step_logits[offset + i] / temperature;

            if (top_k > 0 && top_k < V) {
                std::vector<float> sorted_logits(last_logits);
                std::partial_sort(sorted_logits.begin(),
                                  sorted_logits.begin() + top_k,
                                  sorted_logits.end(),
                                  std::greater<float>());
                float cutoff = sorted_logits[top_k - 1];
                for (size_t i = 0; i < V; ++i) {
                    if (last_logits[i] < cutoff)
                        last_logits[i] = -std::numeric_limits<float>::infinity();
                }
            }

            float max_val = *std::max_element(last_logits.begin(), last_logits.end());
            float sum_exp = 0.0f;
            for (size_t i = 0; i < V; ++i) {
                last_logits[i] = std::exp(last_logits[i] - max_val);
                sum_exp += last_logits[i];
            }
            for (size_t i = 0; i < V; ++i)
                last_logits[i] /= sum_exp;

            std::discrete_distribution<int> dist(last_logits.begin(), last_logits.end());
            int next_token = dist(rng);
            tokens.push_back(next_token);
        }

        return tokens;
    }
};


// ============================================================================
// CHAR DATASET
// ============================================================================

struct char_dataset {
    std::string text;
    std::vector<int> data;
    std::string chars;
    int stoi[256] = {};
    int itos[256] = {};
    size_t vocab_size;
    size_t block_size;

    char_dataset(const std::string& filepath, size_t block_size_)
        : block_size(block_size_)
    {
        std::FILE* f = std::fopen(filepath.c_str(), "rb");
        assert(f && "Failed to open data file");
        std::fseek(f, 0, SEEK_END);
        long fsize = std::ftell(f);
        std::fseek(f, 0, SEEK_SET);
        text.resize(fsize);
        std::fread(text.data(), 1, fsize, f);
        std::fclose(f);

        bool seen[256] = {};
        for (unsigned char c : text)
            seen[c] = true;

        for (int i = 0; i < 256; ++i) {
            if (seen[i])
                chars += static_cast<char>(i);
        }
        vocab_size = chars.size();

        for (size_t i = 0; i < chars.size(); ++i) {
            stoi[static_cast<unsigned char>(chars[i])] = static_cast<int>(i);
            itos[i] = static_cast<unsigned char>(chars[i]);
        }

        data.resize(text.size());
        for (size_t i = 0; i < text.size(); ++i)
            data[i] = stoi[static_cast<unsigned char>(text[i])];
    }

    std::pair<std::vector<int>, std::vector<int>>
    get_batch(size_t batch_size, std::mt19937& rng) const {
        size_t T = block_size;
        std::uniform_int_distribution<size_t> dist(0, data.size() - T - 1);

        std::vector<int> inputs(batch_size * T);
        std::vector<int> targets(batch_size * T);

        for (size_t b = 0; b < batch_size; ++b) {
            size_t start = dist(rng);
            for (size_t t = 0; t < T; ++t) {
                inputs[b * T + t] = data[start + t];
                targets[b * T + t] = data[start + t + 1];
            }
        }
        return {inputs, targets};
    }

    std::string decode(const std::vector<int>& tokens) const {
        std::string result;
        result.reserve(tokens.size());
        for (int t : tokens)
            result += static_cast<char>(itos[t]);
        return result;
    }

    std::vector<int> encode(const std::string& s) const {
        std::vector<int> result(s.size());
        for (size_t i = 0; i < s.size(); ++i)
            result[i] = stoi[static_cast<unsigned char>(s[i])];
        return result;
    }
};


// ============================================================================
// MAIN
// ============================================================================

int main(int argc, char* argv[]) {
    const char* data_path = (argc > 1) ? argv[1] : "data/input.txt";
    std::printf("=== nanoGPT Shakespeare Training ===\n\n");

    gpt_config cfg;
    cfg.block_size = 32;
    cfg.n_layer    = 2;
    cfg.n_head     = 2;
    cfg.n_embd     = 64;
    cfg.dropout_p  = 0.0f;
    cfg.bias       = false;

    // 1. Load data
    std::printf("Loading data from %s...\n", data_path);
    char_dataset dataset(data_path, cfg.block_size);
    cfg.vocab_size = dataset.vocab_size;
    std::printf("Dataset: %zu chars, vocab_size=%zu\n\n",
                dataset.data.size(), dataset.vocab_size);

    // 2. Model
    gpt model(cfg);
    model.init_weights(42);
    std::printf("Model: %zu parameters\n\n", model.param_count());

    // 3. Optimizer + scheduler
    auto params = model.parameters();
    adamw_optimizer<float> optimizer(1e-3f, 0.9f, 0.99f, 1e-8f, 0.1f);

    std::vector<size_t> param_ids;
    param_ids.reserve(params.size());
    for (auto* p : params)
        param_ids.push_back(optimizer.add_param(*p));

    cosine_lr_scheduler<float> scheduler{
        .base_lr      = 1e-3f,
        .min_lr       = 1e-4f,
        .warmup_iters = 100,
        .max_iters    = 2000
    };

    // 4. Training loop
    std::mt19937 rng(42);
    size_t B = 4;
    size_t T = cfg.block_size;
    size_t max_iters = 2000;

    // Keep loss tensor alive across loop body for backward
    tensor loss_tensor;

    auto t_start = std::chrono::high_resolution_clock::now();

    for (size_t iter = 0; iter < max_iters; ++iter) {
        auto [tokens, targets] = dataset.get_batch(B, rng);

        auto& logits_ref = model.forward(tokens, B, T, true, iter);
        loss_tensor = cross_entropy_forward(logits_ref, targets, B * T, cfg.vocab_size);

        loss_tensor.backward();

        clip_grad_norm(params, 1.0f);

        optimizer.learning_rate = scheduler.get_lr(iter);
        optimizer.begin_step();
        for (size_t i = 0; i < params.size(); ++i)
            optimizer.step(param_ids[i], *params[i]);

        for (auto* p : params) p->zero_grad();

        if (iter % 100 == 0 || iter == max_iters - 1) {
            auto t_now = std::chrono::high_resolution_clock::now();
            float elapsed = std::chrono::duration<float>(t_now - t_start).count();
            std::printf("iter %4zu  loss: %.4f  lr: %.2e  time: %.1fs\n",
                        iter, loss_tensor[0], optimizer.learning_rate, elapsed);
        }

        if (iter > 0 && iter % 500 == 0) {
            auto prompt = dataset.encode("\n");
            auto generated = model.generate(prompt, 200, 0.8f, 40, iter);
            std::printf("\n--- Sample at iter %zu ---\n%s\n---\n\n",
                        iter, dataset.decode(generated).c_str());
        }
    }

    // Final generation
    std::printf("\n=== Final Generation ===\n");
    auto prompt = dataset.encode("\nFIRST CITIZEN:\n");
    auto generated = model.generate(prompt, 500, 0.8f, 40, 12345);
    std::printf("%s\n", dataset.decode(generated).c_str());

    return 0;
}
