#pragma once
#include "../tensor.hpp"

#include <cstddef>
#include <cmath>
#include <vector>

namespace nabla::ops {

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

} // namespace nabla::ops

namespace nabla {

// --- matmul_forward ---

template <typename ExecPolicy, scalar T, typename S, typename A>
    requires execution_policy<ExecPolicy>
basic_tensor<T, S, A> matmul_forward(ExecPolicy /*policy*/,
                                      basic_tensor<T, S, A>& a,
                                      basic_tensor<T, S, A>& b,
                                      size_t M, size_t K, size_t N) {
    using tensor_t = basic_tensor<T, S, A>;
    using op_t = ops::matmul<T, S, A>;

    auto op = op_t(a, b, M, K, N);
    auto result = op.forward();

    if (a.requires_grad() || b.requires_grad()) {
        result.set_requires_grad(true);
        result.set_creator(
            std::make_shared<tape_node<op_t, tensor_t>>(std::move(op))
        );
    }
    return result;
}

template <scalar T, typename S, typename A>
basic_tensor<T, S, A> matmul_forward(basic_tensor<T, S, A>& a,
                                      basic_tensor<T, S, A>& b,
                                      size_t M, size_t K, size_t N) {
    return matmul_forward(execution::seq, a, b, M, K, N);
}

} // namespace nabla
