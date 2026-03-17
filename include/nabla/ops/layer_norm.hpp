#pragma once
#include "../tensor.hpp"

#include <cmath>
#include <cstddef>
#include <vector>
#include <memory>

namespace nabla::ops {

template <scalar T, typename Shape, typename Alloc>
struct layer_norm {
    using tensor_type = basic_tensor<T, Shape, Alloc>;

    tensor_type* input;
    tensor_type* gamma;
    tensor_type* beta;      // nullable
    tensor_type  result;
    T            epsilon;

    size_t batch, hidden_size;

    std::vector<T> mean_cache;
    std::vector<T> rstd_cache;

    layer_norm(tensor_type& x, tensor_type& g, tensor_type* b,
               size_t batch_, size_t h, T eps = T{1e-5})
        : input(&x), gamma(&g), beta(b)
        , result(x.shape())
        , epsilon(eps)
        , batch(batch_), hidden_size(h)
        , mean_cache(batch_)
        , rstd_cache(batch_)
    {}

    tensor_type forward() {
        auto xi = input->data();
        auto gi = gamma->data();
        auto ri = result.data();

        for (size_t r = 0; r < batch; ++r) {
            T mean = T{0};
            for (size_t i = 0; i < hidden_size; ++i)
                mean += xi[r * hidden_size + i];
            mean /= static_cast<T>(hidden_size);
            mean_cache[r] = mean;

            T var = T{0};
            for (size_t i = 0; i < hidden_size; ++i) {
                T d = xi[r * hidden_size + i] - mean;
                var += d * d;
            }
            var /= static_cast<T>(hidden_size);
            T rstd = T{1} / std::sqrt(var + epsilon);
            rstd_cache[r] = rstd;

            for (size_t i = 0; i < hidden_size; ++i) {
                T x_hat = (xi[r * hidden_size + i] - mean) * rstd;
                ri[r * hidden_size + i] = x_hat * gi[i];
                if (beta)
                    ri[r * hidden_size + i] += beta->data()[i];
            }
        }
        return result;
    }

    void backward(const tensor_type& grad_output) {
        auto go = grad_output.data();
        auto xi = input->data();
        auto gi = gamma->data();
        T N = static_cast<T>(hidden_size);

        if (gamma->requires_grad()) {
            auto gg = gamma->grad_data();
            for (size_t r = 0; r < batch; ++r) {
                T mean = mean_cache[r];
                T rstd = rstd_cache[r];
                for (size_t i = 0; i < hidden_size; ++i) {
                    T x_hat = (xi[r * hidden_size + i] - mean) * rstd;
                    gg[i] += go[r * hidden_size + i] * x_hat;
                }
            }
        }

        if (beta && beta->requires_grad()) {
            auto gb = beta->grad_data();
            for (size_t r = 0; r < batch; ++r) {
                for (size_t i = 0; i < hidden_size; ++i)
                    gb[i] += go[r * hidden_size + i];
            }
        }

        if (input->requires_grad()) {
            auto gx = input->grad_data();
            for (size_t r = 0; r < batch; ++r) {
                T mean = mean_cache[r];
                T rstd = rstd_cache[r];

                // Precompute dot products
                T dot_go_g = T{0};
                T dot_go_g_xhat = T{0};
                for (size_t i = 0; i < hidden_size; ++i) {
                    T x_hat = (xi[r * hidden_size + i] - mean) * rstd;
                    dot_go_g += go[r * hidden_size + i] * gi[i];
                    dot_go_g_xhat += go[r * hidden_size + i] * gi[i] * x_hat;
                }

                for (size_t i = 0; i < hidden_size; ++i) {
                    T x_hat = (xi[r * hidden_size + i] - mean) * rstd;
                    gx[r * hidden_size + i] += rstd * (
                        go[r * hidden_size + i] * gi[i]
                        - dot_go_g / N
                        - x_hat * dot_go_g_xhat / N
                    );
                }
            }
        }
    }

    auto operands() const {
        return std::vector<tensor_type*>{input, gamma, beta};
    }
};

} // namespace nabla::ops

namespace nabla {

// --- layer_norm_forward ---

template <typename ExecPolicy, scalar T, typename S, typename A>
    requires execution_policy<ExecPolicy>
basic_tensor<T, S, A> layer_norm_forward(ExecPolicy /*policy*/,
                                          basic_tensor<T, S, A>& x,
                                          basic_tensor<T, S, A>& gamma,
                                          basic_tensor<T, S, A>* beta,
                                          size_t batch, size_t h,
                                          T eps = T{1e-5}) {
    using tensor_t = basic_tensor<T, S, A>;
    using op_t = ops::layer_norm<T, S, A>;

    auto op = op_t(x, gamma, beta, batch, h, eps);
    auto result = op.forward();

    if (x.requires_grad() || gamma.requires_grad() || (beta && beta->requires_grad())) {
        result.set_requires_grad(true);
        result.set_creator(
            std::make_shared<tape_node<op_t, tensor_t>>(std::move(op))
        );
    }
    return result;
}

template <scalar T, typename S, typename A>
basic_tensor<T, S, A> layer_norm_forward(basic_tensor<T, S, A>& x,
                                          basic_tensor<T, S, A>& gamma,
                                          basic_tensor<T, S, A>* beta,
                                          size_t batch, size_t h,
                                          T eps = T{1e-5}) {
    return layer_norm_forward(execution::seq, x, gamma, beta, batch, h, eps);
}

} // namespace nabla
