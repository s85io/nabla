#pragma once
#include "../tensor.hpp"

#include <cmath>
#include <limits>
#include <cstddef>
#include <vector>
#include <memory>

namespace nabla::ops {

template <scalar T, typename Shape, typename Alloc>
struct cross_entropy_loss {
    using tensor_type = basic_tensor<T, Shape, Alloc>;

    tensor_type*     logits;
    std::vector<int> targets;
    tensor_type      result;

    size_t batch, vocab_size;

    tensor_type probs;

    cross_entropy_loss(tensor_type& l, const std::vector<int>& t,
                       size_t b, size_t v)
        : logits(&l), targets(t)
        , result(dynamic_shape{{1}})
        , batch(b), vocab_size(v)
        , probs(dynamic_shape{{b, v}})
    {}

    tensor_type forward() {
        auto li = logits->data();
        auto pi = probs.data();
        T total_loss = T{0};

        for (size_t b = 0; b < batch; ++b) {
            T row_max = -std::numeric_limits<T>::infinity();
            for (size_t v = 0; v < vocab_size; ++v)
                row_max = std::max(row_max, li[b * vocab_size + v]);

            T sum_exp = T{0};
            for (size_t v = 0; v < vocab_size; ++v) {
                pi[b * vocab_size + v] = std::exp(li[b * vocab_size + v] - row_max);
                sum_exp += pi[b * vocab_size + v];
            }

            for (size_t v = 0; v < vocab_size; ++v)
                pi[b * vocab_size + v] /= sum_exp;

            int target_idx = targets[b];
            total_loss += -std::log(pi[b * vocab_size + target_idx] + T{1e-10});
        }

        result.data()[0] = total_loss / static_cast<T>(batch);
        return result;
    }

    void backward(const tensor_type& /*grad_output*/) {
        if (!logits->requires_grad()) return;

        auto gl = logits->grad_data();
        auto pi = probs.data();
        T scale = T{1} / static_cast<T>(batch);

        for (size_t b = 0; b < batch; ++b) {
            int target_idx = targets[b];
            for (size_t v = 0; v < vocab_size; ++v) {
                T target_val = (static_cast<int>(v) == target_idx)
                               ? T{1} : T{0};
                gl[b * vocab_size + v] += (pi[b * vocab_size + v] - target_val)
                                          * scale;
            }
        }
    }

    auto operands() const { return std::vector<tensor_type*>{logits}; }
};

} // namespace nabla::ops

namespace nabla {

// --- cross_entropy_forward ---

template <typename ExecPolicy, scalar T, typename S, typename A>
    requires execution_policy<ExecPolicy>
basic_tensor<T, S, A> cross_entropy_forward(ExecPolicy /*policy*/,
                                              basic_tensor<T, S, A>& logits,
                                              const std::vector<int>& targets,
                                              size_t batch, size_t vocab) {
    using tensor_t = basic_tensor<T, S, A>;
    using op_t = ops::cross_entropy_loss<T, S, A>;

    auto op = op_t(logits, targets, batch, vocab);
    auto result = op.forward();

    if (logits.requires_grad()) {
        result.set_requires_grad(true);
        result.set_creator(
            std::make_shared<tape_node<op_t, tensor_t>>(std::move(op))
        );
    }
    return result;
}

template <scalar T, typename S, typename A>
basic_tensor<T, S, A> cross_entropy_forward(basic_tensor<T, S, A>& logits,
                                              const std::vector<int>& targets,
                                              size_t batch, size_t vocab) {
    return cross_entropy_forward(execution::seq, logits, targets, batch, vocab);
}

} // namespace nabla
