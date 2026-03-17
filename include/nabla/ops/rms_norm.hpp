#pragma once
#include "../tensor.hpp"

#include <cmath>
#include <cstddef>
#include <vector>

namespace nabla::ops {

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

} // namespace nabla::ops
