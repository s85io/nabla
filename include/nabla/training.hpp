// ============================================================================
// nabla/training.hpp — Generic training utilities (optimizer, scheduler, etc.)
// ============================================================================
//
// NOT included from nabla.hpp — users include explicitly:
//   #include <nabla/training.hpp>

#pragma once

#include "tensor.hpp"

#include <cmath>
#include <vector>

namespace nabla {


// ============================================================================
// 1. ADAMW OPTIMIZER
// ============================================================================

template <scalar T>
struct adamw_optimizer {
    struct param_state {
        std::vector<T> m;
        std::vector<T> v;
    };

    T learning_rate;
    T beta1;
    T beta2;
    T epsilon;
    T weight_decay;
    size_t step_count = 0;

    std::vector<param_state> states;

    adamw_optimizer(T lr = T{1e-4}, T b1 = T{0.9}, T b2 = T{0.999},
                    T eps = T{1e-8}, T wd = T{0.01})
        : learning_rate(lr), beta1(b1), beta2(b2)
        , epsilon(eps), weight_decay(wd)
    {}

    template <typename Shape, typename Alloc>
    size_t add_param(basic_tensor<T, Shape, Alloc>& param) {
        size_t id = states.size();
        param_state s;
        s.m.resize(param.total_size(), T{0});
        s.v.resize(param.total_size(), T{0});
        states.push_back(std::move(s));
        return id;
    }

    void begin_step() { ++step_count; }

    template <typename Shape, typename Alloc>
    void step(size_t param_id, basic_tensor<T, Shape, Alloc>& param) {
        auto& state = states[param_id];
        auto  p = param.data();
        auto  g = param.grad_data();
        size_t n = param.total_size();

        T bc1 = T{1} - std::pow(beta1, static_cast<T>(step_count));
        T bc2 = T{1} - std::pow(beta2, static_cast<T>(step_count));

        for (size_t i = 0; i < n; ++i) {
            p[i] -= learning_rate * weight_decay * p[i];

            state.m[i] = beta1 * state.m[i] + (T{1} - beta1) * g[i];
            state.v[i] = beta2 * state.v[i] + (T{1} - beta2) * g[i] * g[i];

            T m_hat = state.m[i] / bc1;
            T v_hat = state.v[i] / bc2;

            p[i] -= learning_rate * m_hat / (std::sqrt(v_hat) + epsilon);
        }
    }
};


// ============================================================================
// 2. COSINE LR SCHEDULER
// ============================================================================

template <scalar T>
struct cosine_lr_scheduler {
    T      base_lr;
    T      min_lr;
    size_t warmup_iters;
    size_t max_iters;

    T get_lr(size_t iter) const {
        if (iter < warmup_iters)
            return base_lr * static_cast<T>(iter) / static_cast<T>(warmup_iters);
        if (iter >= max_iters)
            return min_lr;

        T progress = static_cast<T>(iter - warmup_iters)
                     / static_cast<T>(max_iters - warmup_iters);
        T cosine = T{0.5} * (T{1} + std::cos(static_cast<T>(M_PI) * progress));
        return min_lr + (base_lr - min_lr) * cosine;
    }
};


// ============================================================================
// 3. GRADIENT CLIPPING
// ============================================================================

template <scalar T, typename S, typename A>
T clip_grad_norm(std::vector<basic_tensor<T, S, A>*>& params, T max_norm) {
    T total_norm_sq = T{0};
    for (auto* p : params) {
        if (!p->requires_grad()) continue;
        auto g = p->grad();
        for (size_t i = 0; i < g.size(); ++i)
            total_norm_sq += g[i] * g[i];
    }
    T total_norm = std::sqrt(total_norm_sq);

    if (total_norm > max_norm) {
        T scale = max_norm / (total_norm + T{1e-6});
        for (auto* p : params) {
            if (!p->requires_grad()) continue;
            auto gd = p->grad_data();
            for (size_t i = 0; i < p->total_size(); ++i)
                gd[i] *= scale;
        }
    }
    return total_norm;
}


} // namespace nabla
