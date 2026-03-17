#pragma once
#include "../tensor.hpp"

#include <cstddef>
#include <cmath>
#include <vector>

namespace nabla::ops {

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

} // namespace nabla::ops
