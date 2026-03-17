#pragma once
#include "../tensor.hpp"

#include <cstddef>
#include <vector>
#include <memory>

namespace nabla::ops {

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

} // namespace nabla::ops

namespace nabla {

// --- linear_forward ---

template <typename ExecPolicy, scalar T, typename S, typename A>
    requires execution_policy<ExecPolicy>
basic_tensor<T, S, A> linear_forward(ExecPolicy /*policy*/,
                                      basic_tensor<T, S, A>& x,
                                      basic_tensor<T, S, A>& w,
                                      basic_tensor<T, S, A>* bias,
                                      size_t batch, size_t in, size_t out) {
    using tensor_t = basic_tensor<T, S, A>;
    using op_t = ops::linear<T, S, A>;

    auto op = op_t(x, w, bias, batch, in, out);
    auto result = op.forward();

    if (x.requires_grad() || w.requires_grad() || (bias && bias->requires_grad())) {
        result.set_requires_grad(true);
        result.set_creator(
            std::make_shared<tape_node<op_t, tensor_t>>(std::move(op))
        );
    }
    return result;
}

template <scalar T, typename S, typename A>
basic_tensor<T, S, A> linear_forward(basic_tensor<T, S, A>& x,
                                      basic_tensor<T, S, A>& w,
                                      basic_tensor<T, S, A>* bias,
                                      size_t batch, size_t in, size_t out) {
    return linear_forward(execution::seq, x, w, bias, batch, in, out);
}

} // namespace nabla
