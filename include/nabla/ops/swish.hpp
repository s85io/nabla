#pragma once
#include "../tensor.hpp"

#include <memory>

namespace nabla {

// --- swish_forward ---

template <typename ExecPolicy, scalar T, typename S, typename A>
    requires execution_policy<ExecPolicy>
basic_tensor<T, S, A> swish_forward(ExecPolicy /*policy*/,
                                     basic_tensor<T, S, A>& x) {
    using tensor_t = basic_tensor<T, S, A>;
    using op_t = ops::swish<T, S, A>;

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
basic_tensor<T, S, A> swish_forward(basic_tensor<T, S, A>& x) {
    return swish_forward(execution::seq, x);
}

} // namespace nabla
