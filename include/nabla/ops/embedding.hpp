#pragma once
#include "../tensor.hpp"

#include <cstddef>
#include <vector>
#include <memory>

namespace nabla::ops {

template <scalar T, typename Shape, typename Alloc>
struct embedding {
    using tensor_type = basic_tensor<T, Shape, Alloc>;

    tensor_type*        table;
    std::vector<int>    indices;
    tensor_type         result;

    size_t seq_len, hidden_size;

    embedding(tensor_type& tbl, const std::vector<int>& idx, size_t h)
        : table(&tbl), indices(idx)
        , result(dynamic_shape{{idx.size(), h}})
        , seq_len(idx.size()), hidden_size(h)
    {}

    tensor_type forward() {
        auto ti = table->data();
        auto ri = result.data();

        for (size_t s = 0; s < seq_len; ++s) {
            int idx = indices[s];
            for (size_t h = 0; h < hidden_size; ++h) {
                ri[s * hidden_size + h] = ti[idx * hidden_size + h];
            }
        }
        return result;
    }

    void backward(const tensor_type& grad_output) {
        if (!table->requires_grad()) return;

        auto go = grad_output.data();
        auto gt = table->grad_data();

        for (size_t s = 0; s < seq_len; ++s) {
            int idx = indices[s];
            for (size_t h = 0; h < hidden_size; ++h) {
                gt[idx * hidden_size + h] += go[s * hidden_size + h];
            }
        }
    }

    auto operands() const { return std::vector<tensor_type*>{table}; }
};

} // namespace nabla::ops

namespace nabla {

// --- embedding_forward ---

template <typename ExecPolicy, scalar T, typename S, typename A>
    requires execution_policy<ExecPolicy>
basic_tensor<T, S, A> embedding_forward(ExecPolicy /*policy*/,
                                          basic_tensor<T, S, A>& table,
                                          const std::vector<int>& indices,
                                          size_t h) {
    using tensor_t = basic_tensor<T, S, A>;
    using op_t = ops::embedding<T, S, A>;

    auto op = op_t(table, indices, h);
    auto result = op.forward();

    if (table.requires_grad()) {
        result.set_requires_grad(true);
        result.set_creator(
            std::make_shared<tape_node<op_t, tensor_t>>(std::move(op))
        );
    }
    return result;
}

template <scalar T, typename S, typename A>
basic_tensor<T, S, A> embedding_forward(basic_tensor<T, S, A>& table,
                                          const std::vector<int>& indices,
                                          size_t h) {
    return embedding_forward(execution::seq, table, indices, h);
}

} // namespace nabla
