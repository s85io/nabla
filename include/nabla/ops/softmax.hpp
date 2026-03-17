#pragma once
#include "../tensor.hpp"

#include <cmath>
#include <limits>
#include <vector>
#include <memory>

namespace nabla::ops {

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

} // namespace nabla::ops

namespace nabla {

// --- softmax_forward ---

template <typename ExecPolicy, scalar T, typename S, typename A>
    requires execution_policy<ExecPolicy>
basic_tensor<T, S, A> softmax_forward(ExecPolicy /*policy*/,
                                       basic_tensor<T, S, A>& x,
                                       size_t rows, size_t cols) {
    using tensor_t = basic_tensor<T, S, A>;
    using op_t = ops::softmax<T, S, A>;

    auto op = op_t(x, rows, cols);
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
basic_tensor<T, S, A> softmax_forward(basic_tensor<T, S, A>& x,
                                       size_t rows, size_t cols) {
    return softmax_forward(execution::seq, x, rows, cols);
}

} // namespace nabla
