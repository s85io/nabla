#pragma once
#include "../tensor.hpp"

#include <cmath>
#include <cstddef>
#include <vector>

namespace nabla::ops {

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

} // namespace nabla::ops
