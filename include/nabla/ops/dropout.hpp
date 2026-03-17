#pragma once
#include "../tensor.hpp"

#include <random>
#include <cstddef>
#include <vector>
#include <memory>

namespace nabla::ops {

template <scalar T, typename Shape, typename Alloc,
          typename RNG = std::mt19937>
struct dropout {
    using tensor_type = basic_tensor<T, Shape, Alloc>;

    tensor_type* input;
    tensor_type  result;
    T            p;
    bool         training;
    RNG*         rng;

    std::vector<uint8_t> mask;
    T                    scale;

    // Owned RNG for seed-based construction
    std::unique_ptr<RNG> owned_rng;

    dropout(tensor_type& x, T p_, bool training_, RNG& rng_)
        : input(&x), result(x.shape())
        , p(p_), training(training_), rng(&rng_)
        , scale(T{1})
    {}

    dropout(tensor_type& x, T p_, bool training_, uint64_t seed = 0)
        : input(&x), result(x.shape())
        , p(p_), training(training_)
        , scale(T{1})
        , owned_rng(std::make_unique<RNG>(static_cast<typename RNG::result_type>(seed)))
    {
        rng = owned_rng.get();
    }

    tensor_type forward() {
        auto xi = input->data();
        auto ri = result.data();
        size_t n = input->total_size();

        if (!training || p <= T{0}) {
            for (size_t i = 0; i < n; ++i)
                ri[i] = xi[i];
            mask.assign(n, 1);
            scale = T{1};
            return result;
        }

        scale = T{1} / (T{1} - p);
        mask.resize(n);

        std::uniform_real_distribution<T> dist(T{0}, T{1});
        for (size_t i = 0; i < n; ++i) {
            mask[i] = (dist(*rng) >= p) ? 1 : 0;
            ri[i] = xi[i] * static_cast<T>(mask[i]) * scale;
        }
        return result;
    }

    void backward(const tensor_type& grad_output) {
        if (!input->requires_grad()) return;

        auto go = grad_output.data();
        auto gx = input->grad_data();
        size_t n = input->total_size();

        for (size_t i = 0; i < n; ++i)
            gx[i] += go[i] * static_cast<T>(mask[i]) * scale;
    }

    auto operands() const { return std::array<tensor_type*, 1>{input}; }
};

} // namespace nabla::ops

namespace nabla {

// --- dropout_forward ---

template <typename ExecPolicy, scalar T, typename S, typename A, typename RNG>
    requires execution_policy<ExecPolicy>
basic_tensor<T, S, A> dropout_forward(ExecPolicy /*policy*/,
                                       basic_tensor<T, S, A>& x,
                                       T p, bool training, RNG& rng) {
    using tensor_t = basic_tensor<T, S, A>;
    using op_t = ops::dropout<T, S, A, RNG>;

    auto op = op_t(x, p, training, rng);
    auto result = op.forward();

    if (x.requires_grad()) {
        result.set_requires_grad(true);
        result.set_creator(
            std::make_shared<tape_node<op_t, tensor_t>>(std::move(op))
        );
    }
    return result;
}

template <scalar T, typename S, typename A, typename RNG>
basic_tensor<T, S, A> dropout_forward(basic_tensor<T, S, A>& x,
                                       T p, bool training, RNG& rng) {
    return dropout_forward(execution::seq, x, p, training, rng);
}

// Convenience: seed-based dropout
template <typename ExecPolicy, scalar T, typename S, typename A>
    requires execution_policy<ExecPolicy>
basic_tensor<T, S, A> dropout_forward(ExecPolicy /*policy*/,
                                       basic_tensor<T, S, A>& x,
                                       T p, bool training,
                                       uint64_t seed) {
    using tensor_t = basic_tensor<T, S, A>;
    using op_t = ops::dropout<T, S, A>;

    auto op = op_t(x, p, training, seed);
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
basic_tensor<T, S, A> dropout_forward(basic_tensor<T, S, A>& x,
                                       T p, bool training,
                                       uint64_t seed = 0) {
    return dropout_forward(execution::seq, x, p, training, seed);
}

} // namespace nabla
