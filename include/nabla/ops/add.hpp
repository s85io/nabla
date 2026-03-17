#pragma once
#include "../tensor.hpp"

#include <cstddef>
#include <memory>

namespace nabla::ops {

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

} // namespace nabla::ops

namespace nabla {

// --- add_forward ---

template <typename ExecPolicy, scalar T, typename S, typename A>
    requires execution_policy<ExecPolicy>
basic_tensor<T, S, A> add_forward(ExecPolicy /*policy*/,
                                   basic_tensor<T, S, A>& a,
                                   basic_tensor<T, S, A>& b) {
    using tensor_t = basic_tensor<T, S, A>;
    using op_t = ops::add<T, S, A>;

    auto op = op_t(a, b);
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
basic_tensor<T, S, A> add_forward(basic_tensor<T, S, A>& a,
                                   basic_tensor<T, S, A>& b) {
    return add_forward(execution::seq, a, b);
}

} // namespace nabla
