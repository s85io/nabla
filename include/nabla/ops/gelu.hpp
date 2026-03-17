#pragma once
#include "../tensor.hpp"

#include <cmath>
#include <cstddef>
#include <memory>

namespace nabla::ops {

template <scalar T, typename Shape, typename Alloc>
struct gelu {
    using tensor_type = basic_tensor<T, Shape, Alloc>;

    tensor_type* input;
    tensor_type  result;

    explicit gelu(tensor_type& x)
        : input(&x), result(x.shape())
    {}

    tensor_type forward() {
        static constexpr T sqrt_2_over_pi = T{0.7978845608028654};
        static constexpr T coeff = T{0.044715};

        auto xi = input->data();
        auto ri = result.data();
        size_t n = input->total_size();

        for (size_t i = 0; i < n; ++i) {
            T x = xi[i];
            T t = std::tanh(sqrt_2_over_pi * (x + coeff * x * x * x));
            ri[i] = T{0.5} * x * (T{1} + t);
        }
        return result;
    }

    void backward(const tensor_type& grad_output) {
        if (!input->requires_grad()) return;

        static constexpr T sqrt_2_over_pi = T{0.7978845608028654};
        static constexpr T coeff = T{0.044715};

        auto go = grad_output.data();
        auto xi = input->data();
        auto gx = input->grad_data();
        size_t n = input->total_size();

        for (size_t i = 0; i < n; ++i) {
            T x = xi[i];
            T inner = sqrt_2_over_pi * (x + coeff * x * x * x);
            T t = std::tanh(inner);
            T dtanh = T{1} - t * t;
            T dinner = sqrt_2_over_pi * (T{1} + T{3} * coeff * x * x);
            gx[i] += go[i] * (T{0.5} * (T{1} + t) + T{0.5} * x * dtanh * dinner);
        }
    }

    auto operands() const { return std::array<tensor_type*, 1>{input}; }
};

} // namespace nabla::ops

namespace nabla {

// --- gelu_forward ---

template <typename ExecPolicy, scalar T, typename S, typename A>
    requires execution_policy<ExecPolicy>
basic_tensor<T, S, A> gelu_forward(ExecPolicy /*policy*/,
                                    basic_tensor<T, S, A>& x) {
    using tensor_t = basic_tensor<T, S, A>;
    using op_t = ops::gelu<T, S, A>;

    auto op = op_t(x);
    auto result = op.forward();

    if (x.requires_grad()) {
        result.set_requires_grad(true);
        result.set_creator(
            std::make_shared<tape_node<op_t, tensor_t>>(std::move(op))
        );
    }
    return result;
}

template <scalar T, typename S, typename A>
basic_tensor<T, S, A> gelu_forward(basic_tensor<T, S, A>& x) {
    return gelu_forward(execution::seq, x);
}

} // namespace nabla
