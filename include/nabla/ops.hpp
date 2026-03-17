// ============================================================================
// nabla/ops.hpp — Differentiable operations for transformers
// ============================================================================

#pragma once

#include "tensor.hpp"

#include <cstddef>
#include <cmath>
#include <numeric>
#include <algorithm>
#include <limits>
#include <vector>
#include <span>
#include <cassert>

namespace nabla::ops {


// ============================================================================
// 1. MATMUL
// ============================================================================

template <scalar T, typename Shape, typename Alloc>
struct matmul {
    using tensor_type = basic_tensor<T, Shape, Alloc>;

    tensor_type* A;
    tensor_type* B;
    tensor_type  result;

    size_t M, K, N;

    matmul(tensor_type& a, tensor_type& b, size_t m, size_t k, size_t n)
        : A(&a), B(&b)
        , result(dynamic_shape{{m, n}})
        , M(m), K(k), N(n)
    {}

    tensor_type forward() {
        auto ra = A->data();
        auto rb = B->data();
        auto rc = result.data();

        for (size_t i = 0; i < M; ++i) {
            for (size_t j = 0; j < N; ++j) {
                T sum = T{0};
                for (size_t k = 0; k < K; ++k) {
                    sum += ra[i * K + k] * rb[k * N + j];
                }
                rc[i * N + j] = sum;
            }
        }
        return result;
    }

    void backward(const tensor_type& grad_output) {
        auto go = grad_output.data();

        if (A->requires_grad()) {
            auto ga = A->grad_data();
            auto rb = B->data();
            for (size_t i = 0; i < M; ++i) {
                for (size_t k = 0; k < K; ++k) {
                    T sum = T{0};
                    for (size_t j = 0; j < N; ++j) {
                        sum += go[i * N + j] * rb[k * N + j];
                    }
                    ga[i * K + k] += sum;
                }
            }
        }

        if (B->requires_grad()) {
            auto gb = B->grad_data();
            auto ra = A->data();
            for (size_t k = 0; k < K; ++k) {
                for (size_t j = 0; j < N; ++j) {
                    T sum = T{0};
                    for (size_t i = 0; i < M; ++i) {
                        sum += ra[i * K + k] * go[i * N + j];
                    }
                    gb[k * N + j] += sum;
                }
            }
        }
    }

    auto operands() const { return std::array<tensor_type*, 2>{A, B}; }
};


// ============================================================================
// 2. LINEAR — y = x @ W^T + b
// ============================================================================

template <scalar T, typename Shape, typename Alloc>
struct linear {
    using tensor_type = basic_tensor<T, Shape, Alloc>;

    tensor_type* input;
    tensor_type* weight;
    tensor_type* bias;
    tensor_type  result;

    size_t batch, in_features, out_features;

    linear(tensor_type& x, tensor_type& w, tensor_type* b,
           size_t batch_, size_t in_, size_t out_)
        : input(&x), weight(&w), bias(b)
        , result(dynamic_shape{{batch_, out_}})
        , batch(batch_), in_features(in_), out_features(out_)
    {}

    tensor_type forward() {
        auto xi = input->data();
        auto wi = weight->data();
        auto ri = result.data();

        for (size_t b = 0; b < batch; ++b) {
            for (size_t o = 0; o < out_features; ++o) {
                T sum = T{0};
                for (size_t i = 0; i < in_features; ++i) {
                    sum += xi[b * in_features + i] * wi[o * in_features + i];
                }
                if (bias) sum += bias->data()[o];
                ri[b * out_features + o] = sum;
            }
        }
        return result;
    }

    void backward(const tensor_type& grad_output) {
        auto go = grad_output.data();

        if (input->requires_grad()) {
            auto gx = input->grad_data();
            auto wi = weight->data();
            for (size_t b = 0; b < batch; ++b) {
                for (size_t i = 0; i < in_features; ++i) {
                    T sum = T{0};
                    for (size_t o = 0; o < out_features; ++o) {
                        sum += go[b * out_features + o] * wi[o * in_features + i];
                    }
                    gx[b * in_features + i] += sum;
                }
            }
        }

        if (weight->requires_grad()) {
            auto gw = weight->grad_data();
            auto xi = input->data();
            for (size_t o = 0; o < out_features; ++o) {
                for (size_t i = 0; i < in_features; ++i) {
                    T sum = T{0};
                    for (size_t b = 0; b < batch; ++b) {
                        sum += go[b * out_features + o] * xi[b * in_features + i];
                    }
                    gw[o * in_features + i] += sum;
                }
            }
        }

        if (bias && bias->requires_grad()) {
            auto gb = bias->grad_data();
            for (size_t o = 0; o < out_features; ++o) {
                T sum = T{0};
                for (size_t b = 0; b < batch; ++b) {
                    sum += go[b * out_features + o];
                }
                gb[o] += sum;
            }
        }
    }

    auto operands() const { return std::vector<tensor_type*>{input, weight, bias}; }
};


// ============================================================================
// 3. SOFTMAX
// ============================================================================

template <scalar T, typename Shape, typename Alloc>
struct softmax {
    using tensor_type = basic_tensor<T, Shape, Alloc>;

    tensor_type* input;
    tensor_type  result;

    size_t rows, cols;

    softmax(tensor_type& x, size_t rows_, size_t cols_)
        : input(&x), result(x.shape()), rows(rows_), cols(cols_)
    {}

    tensor_type forward() {
        auto xi = input->data();
        auto ri = result.data();

        for (size_t r = 0; r < rows; ++r) {
            T row_max = -std::numeric_limits<T>::infinity();
            for (size_t c = 0; c < cols; ++c) {
                row_max = std::max(row_max, xi[r * cols + c]);
            }

            T sum_exp = T{0};
            for (size_t c = 0; c < cols; ++c) {
                ri[r * cols + c] = std::exp(xi[r * cols + c] - row_max);
                sum_exp += ri[r * cols + c];
            }

            for (size_t c = 0; c < cols; ++c) {
                ri[r * cols + c] /= sum_exp;
            }
        }
        return result;
    }

    void backward(const tensor_type& grad_output) {
        if (!input->requires_grad()) return;

        auto go = grad_output.data();
        auto pi = result.data();
        auto gx = input->grad_data();

        for (size_t r = 0; r < rows; ++r) {
            T dot = T{0};
            for (size_t c = 0; c < cols; ++c) {
                dot += go[r * cols + c] * pi[r * cols + c];
            }

            for (size_t c = 0; c < cols; ++c) {
                gx[r * cols + c] += pi[r * cols + c]
                                    * (go[r * cols + c] - dot);
            }
        }
    }

    auto operands() const { return std::array<tensor_type*, 1>{input}; }
};


// ============================================================================
// 4. RMS_NORM (op struct with backward)
// ============================================================================

template <scalar T, typename Shape, typename Alloc>
struct rms_norm {
    using tensor_type = basic_tensor<T, Shape, Alloc>;

    tensor_type* input;
    tensor_type* gamma;
    tensor_type  result;
    T            epsilon;

    T            rms_cached;
    size_t       hidden_size;

    rms_norm(tensor_type& x, tensor_type& g, size_t h, T eps = T{1e-6})
        : input(&x), gamma(&g), result(x.shape())
        , epsilon(eps), hidden_size(h)
    {}

    tensor_type forward() {
        auto xi = input->data();
        auto gi = gamma->data();
        auto ri = result.data();

        T sum_sq = T{0};
        for (size_t i = 0; i < hidden_size; ++i) {
            sum_sq += xi[i] * xi[i];
        }
        rms_cached = std::sqrt(sum_sq / static_cast<T>(hidden_size) + epsilon);

        for (size_t i = 0; i < hidden_size; ++i) {
            ri[i] = (xi[i] / rms_cached) * gi[i];
        }
        return result;
    }

    void backward(const tensor_type& grad_output) {
        auto go = grad_output.data();
        auto xi = input->data();
        auto gi = gamma->data();
        T N = static_cast<T>(hidden_size);
        T rms_sq = rms_cached * rms_cached;

        if (gamma->requires_grad()) {
            auto gg = gamma->grad_data();
            for (size_t i = 0; i < hidden_size; ++i) {
                gg[i] += go[i] * xi[i] / rms_cached;
            }
        }

        if (input->requires_grad()) {
            auto gx = input->grad_data();

            T dot = T{0};
            for (size_t j = 0; j < hidden_size; ++j) {
                dot += go[j] * gi[j] * xi[j];
            }

            for (size_t i = 0; i < hidden_size; ++i) {
                T grad = (gi[i] / rms_cached)
                         * (go[i] - xi[i] * dot / (N * rms_sq));
                gx[i] += grad;
            }
        }
    }

    auto operands() const { return std::array<tensor_type*, 2>{input, gamma}; }
};


// ============================================================================
// 5. ADD
// ============================================================================

template <scalar T, typename Shape, typename Alloc>
struct add {
    using tensor_type = basic_tensor<T, Shape, Alloc>;

    tensor_type* a;
    tensor_type* b;
    tensor_type  result;

    add(tensor_type& a_, tensor_type& b_)
        : a(&a_), b(&b_), result(a_.shape())
    {}

    tensor_type forward() {
        auto sa = a->as_span();
        auto sb = b->as_span();
        auto sr = result.as_span();
        for (size_t i = 0; i < sa.size(); ++i)
            sr[i] = sa[i] + sb[i];
        return result;
    }

    void backward(const tensor_type& grad_output) {
        auto go = grad_output.as_span();
        if (a->requires_grad()) {
            for (size_t i = 0; i < go.size(); ++i)
                a->grad_data()[i] += go[i];
        }
        if (b->requires_grad()) {
            for (size_t i = 0; i < go.size(); ++i)
                b->grad_data()[i] += go[i];
        }
    }

    auto operands() const { return std::array<tensor_type*, 2>{a, b}; }
};


// ============================================================================
// 6. EMBEDDING
// ============================================================================

template <scalar T, typename Shape, typename Alloc>
struct embedding {
    using tensor_type = basic_tensor<T, Shape, Alloc>;

    tensor_type*        table;
    std::vector<int>    indices;
    tensor_type         result;

    size_t seq_len, hidden_size;

    embedding(tensor_type& tbl, const std::vector<int>& idx, size_t h)
        : table(&tbl), indices(idx)
        , result(dynamic_shape{{idx.size(), h}})
        , seq_len(idx.size()), hidden_size(h)
    {}

    tensor_type forward() {
        auto ti = table->data();
        auto ri = result.data();

        for (size_t s = 0; s < seq_len; ++s) {
            int idx = indices[s];
            for (size_t h = 0; h < hidden_size; ++h) {
                ri[s * hidden_size + h] = ti[idx * hidden_size + h];
            }
        }
        return result;
    }

    void backward(const tensor_type& grad_output) {
        if (!table->requires_grad()) return;

        auto go = grad_output.data();
        auto gt = table->grad_data();

        for (size_t s = 0; s < seq_len; ++s) {
            int idx = indices[s];
            for (size_t h = 0; h < hidden_size; ++h) {
                gt[idx * hidden_size + h] += go[s * hidden_size + h];
            }
        }
    }

    auto operands() const { return std::vector<tensor_type*>{table}; }
};


// ============================================================================
// 7. ROPE
// ============================================================================

template <scalar T, typename Shape, typename Alloc>
struct rope {
    using tensor_type = basic_tensor<T, Shape, Alloc>;

    tensor_type* input;
    tensor_type  result;

    size_t seq_len, head_dim;

    std::vector<T> cos_cache;
    std::vector<T> sin_cache;

    rope(tensor_type& x, size_t seq, size_t hdim)
        : input(&x), result(x.shape())
        , seq_len(seq), head_dim(hdim)
        , cos_cache(seq * hdim / 2)
        , sin_cache(seq * hdim / 2)
    {}

    tensor_type forward() {
        auto xi = input->data();
        auto ri = result.data();
        size_t half_dim = head_dim / 2;

        for (size_t pos = 0; pos < seq_len; ++pos) {
            for (size_t k = 0; k < half_dim; ++k) {
                T freq = T{1} / std::pow(T{10000},
                    static_cast<T>(2 * k) / static_cast<T>(head_dim));
                T theta = static_cast<T>(pos) * freq;

                T cos_t = std::cos(theta);
                T sin_t = std::sin(theta);

                cos_cache[pos * half_dim + k] = cos_t;
                sin_cache[pos * half_dim + k] = sin_t;

                size_t idx0 = pos * head_dim + 2 * k;
                size_t idx1 = pos * head_dim + 2 * k + 1;

                T x0 = xi[idx0];
                T x1 = xi[idx1];

                ri[idx0] = x0 * cos_t - x1 * sin_t;
                ri[idx1] = x0 * sin_t + x1 * cos_t;
            }
        }
        return result;
    }

    void backward(const tensor_type& grad_output) {
        if (!input->requires_grad()) return;

        auto go = grad_output.data();
        auto gx = input->grad_data();
        size_t half_dim = head_dim / 2;

        for (size_t pos = 0; pos < seq_len; ++pos) {
            for (size_t k = 0; k < half_dim; ++k) {
                T cos_t = cos_cache[pos * half_dim + k];
                T sin_t = sin_cache[pos * half_dim + k];

                size_t idx0 = pos * head_dim + 2 * k;
                size_t idx1 = pos * head_dim + 2 * k + 1;

                T g0 = go[idx0];
                T g1 = go[idx1];

                gx[idx0] += g0 * cos_t + g1 * sin_t;
                gx[idx1] += -g0 * sin_t + g1 * cos_t;
            }
        }
    }

    auto operands() const { return std::array<tensor_type*, 1>{input}; }
};


// ============================================================================
// 8. SWIGLU FFN
// ============================================================================

template <scalar T, typename Shape, typename Alloc>
struct swiglu_ffn {
    using tensor_type = basic_tensor<T, Shape, Alloc>;

    tensor_type* input;
    tensor_type* W_gate;
    tensor_type* W_up;
    tensor_type* W_down;
    tensor_type  result;

    size_t batch, hidden, intermediate;

    tensor_type gate_proj;
    tensor_type gate_activated;
    tensor_type up_proj;
    tensor_type gated;
    tensor_type sigmoid_cache;

    swiglu_ffn(tensor_type& x,
               tensor_type& wg, tensor_type& wu, tensor_type& wd,
               size_t b, size_t h, size_t inter)
        : input(&x), W_gate(&wg), W_up(&wu), W_down(&wd)
        , result(dynamic_shape{{b, h}})
        , batch(b), hidden(h), intermediate(inter)
        , gate_proj(dynamic_shape{{b, inter}})
        , gate_activated(dynamic_shape{{b, inter}})
        , up_proj(dynamic_shape{{b, inter}})
        , gated(dynamic_shape{{b, inter}})
        , sigmoid_cache(dynamic_shape{{b, inter}})
    {}

    tensor_type forward() {
        size_t total = batch * intermediate;

        _matmul_nt(input->data(), W_gate->data(), gate_proj.data(),
                   batch, hidden, intermediate);

        _matmul_nt(input->data(), W_up->data(), up_proj.data(),
                   batch, hidden, intermediate);

        for (size_t i = 0; i < total; ++i) {
            T x = gate_proj.data()[i];
            T sig = T{1} / (T{1} + std::exp(-x));
            sigmoid_cache.data()[i] = sig;
            gate_activated.data()[i] = x * sig;
        }

        for (size_t i = 0; i < total; ++i) {
            gated.data()[i] = gate_activated.data()[i] * up_proj.data()[i];
        }

        _matmul_nt(gated.data(), W_down->data(), result.data(),
                   batch, intermediate, hidden);

        return result;
    }

    void backward(const tensor_type& grad_output) {
        size_t total = batch * intermediate;
        auto go = grad_output.data();

        std::vector<T> d_gated(total, T{0});
        std::vector<T> d_gate_act(total, T{0});
        std::vector<T> d_up_proj(total, T{0});
        std::vector<T> d_gate_proj(total, T{0});

        _matmul_nn(go, W_down->data(), d_gated.data(),
                   batch, hidden, intermediate);

        if (W_down->requires_grad()) {
            _matmul_tn(gated.data(), go, W_down->grad_data(),
                       intermediate, batch, hidden);
        }

        for (size_t i = 0; i < total; ++i) {
            d_gate_act[i] = d_gated[i] * up_proj.data()[i];
            d_up_proj[i]  = d_gated[i] * gate_activated.data()[i];
        }

        for (size_t i = 0; i < total; ++i) {
            T x = gate_proj.data()[i];
            T sig = sigmoid_cache.data()[i];
            T swish_grad = sig + x * sig * (T{1} - sig);
            d_gate_proj[i] = d_gate_act[i] * swish_grad;
        }

        if (input->requires_grad()) {
            _matmul_nn(d_up_proj.data(), W_up->data(),
                       input->grad_data(), batch, intermediate, hidden);
        }
        if (W_up->requires_grad()) {
            _matmul_tn(input->data(), d_up_proj.data(),
                       W_up->grad_data(), hidden, batch, intermediate);
        }

        if (input->requires_grad()) {
            _matmul_nn(d_gate_proj.data(), W_gate->data(),
                       input->grad_data(), batch, intermediate, hidden);
        }
        if (W_gate->requires_grad()) {
            _matmul_tn(input->data(), d_gate_proj.data(),
                       W_gate->grad_data(), hidden, batch, intermediate);
        }
    }

    auto operands() const {
        return std::vector<tensor_type*>{input, W_gate, W_up, W_down};
    }

private:
    static void _matmul_nt(const T* A, const T* B, T* C,
                            size_t M, size_t K, size_t N) {
        for (size_t i = 0; i < M; ++i)
            for (size_t j = 0; j < N; ++j) {
                T sum = T{0};
                for (size_t k = 0; k < K; ++k)
                    sum += A[i * K + k] * B[j * K + k];
                C[i * N + j] = sum;
            }
    }

    static void _matmul_nn(const T* A, const T* B, T* C,
                            size_t M, size_t K, size_t N) {
        for (size_t i = 0; i < M; ++i)
            for (size_t j = 0; j < N; ++j) {
                T sum = T{0};
                for (size_t k = 0; k < K; ++k)
                    sum += A[i * K + k] * B[k * N + j];
                C[i * N + j] += sum;
            }
    }

    static void _matmul_tn(const T* A, const T* B, T* C,
                            size_t M, size_t K, size_t N) {
        for (size_t k = 0; k < K; ++k)
            for (size_t m = 0; m < M; ++m)
                for (size_t n = 0; n < N; ++n)
                    C[m * N + n] += A[k * M + m] * B[k * N + n];
    }
};


// ============================================================================
// 9. CROSS ENTROPY LOSS
// ============================================================================

template <scalar T, typename Shape, typename Alloc>
struct cross_entropy_loss {
    using tensor_type = basic_tensor<T, Shape, Alloc>;

    tensor_type*     logits;
    std::vector<int> targets;
    tensor_type      result;

    size_t batch, vocab_size;

    tensor_type probs;

    cross_entropy_loss(tensor_type& l, const std::vector<int>& t,
                       size_t b, size_t v)
        : logits(&l), targets(t)
        , result(dynamic_shape{{1}})
        , batch(b), vocab_size(v)
        , probs(dynamic_shape{{b, v}})
    {}

    tensor_type forward() {
        auto li = logits->data();
        auto pi = probs.data();
        T total_loss = T{0};

        for (size_t b = 0; b < batch; ++b) {
            T row_max = -std::numeric_limits<T>::infinity();
            for (size_t v = 0; v < vocab_size; ++v)
                row_max = std::max(row_max, li[b * vocab_size + v]);

            T sum_exp = T{0};
            for (size_t v = 0; v < vocab_size; ++v) {
                pi[b * vocab_size + v] = std::exp(li[b * vocab_size + v] - row_max);
                sum_exp += pi[b * vocab_size + v];
            }

            for (size_t v = 0; v < vocab_size; ++v)
                pi[b * vocab_size + v] /= sum_exp;

            int target_idx = targets[b];
            total_loss += -std::log(pi[b * vocab_size + target_idx] + T{1e-10});
        }

        result.data()[0] = total_loss / static_cast<T>(batch);
        return result;
    }

    void backward(const tensor_type& /*grad_output*/) {
        if (!logits->requires_grad()) return;

        auto gl = logits->grad_data();
        auto pi = probs.data();
        T scale = T{1} / static_cast<T>(batch);

        for (size_t b = 0; b < batch; ++b) {
            int target_idx = targets[b];
            for (size_t v = 0; v < vocab_size; ++v) {
                T target_val = (static_cast<int>(v) == target_idx)
                               ? T{1} : T{0};
                gl[b * vocab_size + v] += (pi[b * vocab_size + v] - target_val)
                                          * scale;
            }
        }
    }

    auto operands() const { return std::vector<tensor_type*>{logits}; }
};


// ============================================================================
// 10. MULTI_HEAD_ATTENTION
// ============================================================================

template <scalar T, typename Shape, typename Alloc>
struct multi_head_attention {
    using tensor_type = basic_tensor<T, Shape, Alloc>;

    tensor_type* input;
    tensor_type* W_q;
    tensor_type* W_k;
    tensor_type* W_v;
    tensor_type* W_out;
    tensor_type  result;

    size_t batch, seq_len, hidden, num_heads, head_dim;

    tensor_type Q, K, V;
    tensor_type attn_weights;
    tensor_type attn_output;

    multi_head_attention(
        tensor_type& x,
        tensor_type& wq, tensor_type& wk, tensor_type& wv, tensor_type& wo,
        size_t b, size_t s, size_t h, size_t nh)
        : input(&x), W_q(&wq), W_k(&wk), W_v(&wv), W_out(&wo)
        , result(x.shape())
        , batch(b), seq_len(s), hidden(h), num_heads(nh)
        , head_dim(h / nh)
        , Q(dynamic_shape{{b * s, h}})
        , K(dynamic_shape{{b * s, h}})
        , V(dynamic_shape{{b * s, h}})
        , attn_weights(dynamic_shape{{b * nh, s, s}})
        , attn_output(dynamic_shape{{b * s, h}})
    {}

    tensor_type forward() {
        size_t BS = batch * seq_len;

        _linear(input->data(), W_q->data(), Q.data(), BS, hidden, hidden);
        _linear(input->data(), W_k->data(), K.data(), BS, hidden, hidden);
        _linear(input->data(), W_v->data(), V.data(), BS, hidden, hidden);

        T scale = T{1} / std::sqrt(static_cast<T>(head_dim));
        auto aw = attn_weights.data();

        for (size_t b = 0; b < batch; ++b) {
            for (size_t h = 0; h < num_heads; ++h) {
                for (size_t i = 0; i < seq_len; ++i) {
                    for (size_t j = 0; j < seq_len; ++j) {
                        T dot = T{0};
                        for (size_t d = 0; d < head_dim; ++d) {
                            size_t q_idx = (b * seq_len + i) * hidden
                                           + h * head_dim + d;
                            size_t k_idx = (b * seq_len + j) * hidden
                                           + h * head_dim + d;
                            dot += Q.data()[q_idx] * K.data()[k_idx];
                        }
                        size_t w_idx = (b * num_heads + h) * seq_len * seq_len
                                       + i * seq_len + j;
                        aw[w_idx] = dot * scale;

                        if (j > i) aw[w_idx] = -std::numeric_limits<T>::infinity();
                    }
                }
            }
        }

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

        auto ao = attn_output.data();
        std::fill_n(ao, batch * seq_len * hidden, T{0});

        for (size_t b = 0; b < batch; ++b) {
            for (size_t h = 0; h < num_heads; ++h) {
                for (size_t i = 0; i < seq_len; ++i) {
                    for (size_t j = 0; j < seq_len; ++j) {
                        T w = aw[(b * num_heads + h) * seq_len * seq_len
                                 + i * seq_len + j];
                        for (size_t d = 0; d < head_dim; ++d) {
                            size_t o_idx = (b * seq_len + i) * hidden
                                           + h * head_dim + d;
                            size_t v_idx = (b * seq_len + j) * hidden
                                           + h * head_dim + d;
                            ao[o_idx] += w * V.data()[v_idx];
                        }
                    }
                }
            }
        }

        _linear(ao, W_out->data(), result.data(), BS, hidden, hidden);

        return result;
    }

    void backward(const tensor_type& grad_output) {
        size_t BS = batch * seq_len;
        auto go = grad_output.data();

        // 6' backward through W_out
        std::vector<T> d_ao(BS * hidden, T{0});
        {
            auto wo = W_out->data();
            for (size_t i = 0; i < BS; ++i)
                for (size_t j = 0; j < hidden; ++j) {
                    T sum = T{0};
                    for (size_t k = 0; k < hidden; ++k)
                        sum += go[i * hidden + k] * wo[k * hidden + j];
                    d_ao[i * hidden + j] = sum;
                }
        }
        if (W_out->requires_grad()) {
            auto gwo = W_out->grad_data();
            auto ao = attn_output.data();
            for (size_t o = 0; o < hidden; ++o)
                for (size_t i_feat = 0; i_feat < hidden; ++i_feat) {
                    T sum = T{0};
                    for (size_t b_idx = 0; b_idx < BS; ++b_idx)
                        sum += go[b_idx * hidden + o] * ao[b_idx * hidden + i_feat];
                    gwo[o * hidden + i_feat] += sum;
                }
        }

        // 5' backward through weights @ V
        auto aw = attn_weights.data();
        std::vector<T> d_weights(batch * num_heads * seq_len * seq_len, T{0});
        std::vector<T> d_V(BS * hidden, T{0});

        for (size_t b = 0; b < batch; ++b) {
            for (size_t h = 0; h < num_heads; ++h) {
                for (size_t i = 0; i < seq_len; ++i) {
                    for (size_t j = 0; j < seq_len; ++j) {
                        T dw = T{0};
                        for (size_t d = 0; d < head_dim; ++d) {
                            size_t o_idx = (b * seq_len + i) * hidden + h * head_dim + d;
                            size_t v_idx = (b * seq_len + j) * hidden + h * head_dim + d;
                            dw += d_ao[o_idx] * V.data()[v_idx];
                            d_V[v_idx] += aw[(b * num_heads + h) * seq_len * seq_len + i * seq_len + j] * d_ao[o_idx];
                        }
                        d_weights[(b * num_heads + h) * seq_len * seq_len + i * seq_len + j] = dw;
                    }
                }
            }
        }

        // 4' backward through softmax
        std::vector<T> d_scores(batch * num_heads * seq_len * seq_len, T{0});
        for (size_t bh = 0; bh < batch * num_heads; ++bh) {
            for (size_t i = 0; i < seq_len; ++i) {
                size_t offset = bh * seq_len * seq_len + i * seq_len;
                T dot = T{0};
                for (size_t j = 0; j < seq_len; ++j)
                    dot += d_weights[offset + j] * aw[offset + j];
                for (size_t j = 0; j < seq_len; ++j)
                    d_scores[offset + j] = aw[offset + j] * (d_weights[offset + j] - dot);
            }
        }

        // 3' backward through QK^T / sqrt(d)
        T scale = T{1} / std::sqrt(static_cast<T>(head_dim));
        std::vector<T> d_Q(BS * hidden, T{0});
        std::vector<T> d_K(BS * hidden, T{0});

        for (size_t b = 0; b < batch; ++b) {
            for (size_t h = 0; h < num_heads; ++h) {
                for (size_t i = 0; i < seq_len; ++i) {
                    for (size_t j = 0; j < seq_len; ++j) {
                        T ds = d_scores[(b * num_heads + h) * seq_len * seq_len + i * seq_len + j] * scale;
                        for (size_t d = 0; d < head_dim; ++d) {
                            size_t q_idx = (b * seq_len + i) * hidden + h * head_dim + d;
                            size_t k_idx = (b * seq_len + j) * hidden + h * head_dim + d;
                            d_Q[q_idx] += ds * K.data()[k_idx];
                            d_K[k_idx] += ds * Q.data()[q_idx];
                        }
                    }
                }
            }
        }

        // 1' backward through Q/K/V projections
        if (input->requires_grad()) {
            auto gx = input->grad_data();
            // d_input += d_Q @ W_q + d_K @ W_k + d_V @ W_v
            for (size_t i = 0; i < BS; ++i)
                for (size_t j = 0; j < hidden; ++j) {
                    T sum = T{0};
                    for (size_t k = 0; k < hidden; ++k) {
                        sum += d_Q[i * hidden + k] * W_q->data()[k * hidden + j];
                        sum += d_K[i * hidden + k] * W_k->data()[k * hidden + j];
                        sum += d_V[i * hidden + k] * W_v->data()[k * hidden + j];
                    }
                    gx[i * hidden + j] += sum;
                }
        }

        // Weight gradients for W_q, W_k, W_v
        auto xi = input->data();
        auto update_weight_grad = [&](const T* d_proj, tensor_type* W) {
            if (!W->requires_grad()) return;
            auto gw = W->grad_data();
            for (size_t o = 0; o < hidden; ++o)
                for (size_t i_feat = 0; i_feat < hidden; ++i_feat) {
                    T sum = T{0};
                    for (size_t b_idx = 0; b_idx < BS; ++b_idx)
                        sum += d_proj[b_idx * hidden + o] * xi[b_idx * hidden + i_feat];
                    gw[o * hidden + i_feat] += sum;
                }
        };

        update_weight_grad(d_Q.data(), W_q);
        update_weight_grad(d_K.data(), W_k);
        update_weight_grad(d_V.data(), W_v);
    }

    auto operands() const {
        return std::vector<tensor_type*>{input, W_q, W_k, W_v, W_out};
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


// ============================================================================
// 11. ADAMW OPTIMIZER
// ============================================================================

template <scalar T>
struct adamw_optimizer {
    struct param_state {
        std::vector<T> m;
        std::vector<T> v;
    };

    T learning_rate;
    T beta1;
    T beta2;
    T epsilon;
    T weight_decay;
    size_t step_count = 0;

    std::vector<param_state> states;

    adamw_optimizer(T lr = T{1e-4}, T b1 = T{0.9}, T b2 = T{0.999},
                    T eps = T{1e-8}, T wd = T{0.01})
        : learning_rate(lr), beta1(b1), beta2(b2)
        , epsilon(eps), weight_decay(wd)
    {}

    template <typename Shape, typename Alloc>
    size_t add_param(basic_tensor<T, Shape, Alloc>& param) {
        size_t id = states.size();
        param_state s;
        s.m.resize(param.total_size(), T{0});
        s.v.resize(param.total_size(), T{0});
        states.push_back(std::move(s));
        return id;
    }

    template <typename Shape, typename Alloc>
    void step(size_t param_id, basic_tensor<T, Shape, Alloc>& param) {
        step_count++;

        auto& state = states[param_id];
        auto  p = param.data();
        auto  g = param.grad_data();
        size_t n = param.total_size();

        T bc1 = T{1} - std::pow(beta1, static_cast<T>(step_count));
        T bc2 = T{1} - std::pow(beta2, static_cast<T>(step_count));

        for (size_t i = 0; i < n; ++i) {
            p[i] -= learning_rate * weight_decay * p[i];

            state.m[i] = beta1 * state.m[i] + (T{1} - beta1) * g[i];
            state.v[i] = beta2 * state.v[i] + (T{1} - beta2) * g[i] * g[i];

            T m_hat = state.m[i] / bc1;
            T v_hat = state.v[i] / bc2;

            p[i] -= learning_rate * m_hat / (std::sqrt(v_hat) + epsilon);
        }
    }
};


} // namespace nabla::ops
