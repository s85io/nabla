#pragma once
#include "../tensor.hpp"

#include <cmath>
#include <limits>
#include <cstddef>
#include <vector>
#include <cassert>

namespace nabla::ops {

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

} // namespace nabla::ops
