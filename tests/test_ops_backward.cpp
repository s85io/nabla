#include <nabla/ops.hpp>
#include <cassert>
#include <cmath>
#include <cstdio>
#include <vector>
#include <random>
#include <functional>

using namespace nabla;

using T = float;
using S = dynamic_shape;
using A = std::allocator<float>;
using TensorT = basic_tensor<T, S, A>;

constexpr float FD_EPS = 1e-4f;
constexpr float TOL = 1e-3f;

bool approx(float a, float b, float tol = TOL) {
    return std::fabs(a - b) < tol;
}

// Fill tensor with small random values
void fill_random(TensorT& t, std::mt19937& rng) {
    std::uniform_real_distribution<float> dist(-0.5f, 0.5f);
    for (size_t i = 0; i < t.total_size(); ++i) {
        t[i] = dist(rng);
    }
}

// Numerical gradient check: for each element of `param`, perturb by eps,
// run forward twice, compute (f(x+eps) - f(x-eps)) / (2*eps)
// Compare with analytical gradient.
template <typename ForwardFn>
bool check_gradient(TensorT& param, ForwardFn forward_fn, float tol = TOL) {
    // First compute analytical gradient
    param.set_requires_grad(true);
    param.zero_grad();

    auto loss_tensor = forward_fn();
    assert(loss_tensor.total_size() == 1);
    float loss_val = loss_tensor[0];

    // We need to manually call backward on the op
    // Instead, use finite differences and compare with the gradient
    // that was set by backward

    for (size_t i = 0; i < param.total_size(); ++i) {
        float orig = param[i];

        param[i] = orig + FD_EPS;
        auto loss_plus = forward_fn();

        param[i] = orig - FD_EPS;
        auto loss_minus = forward_fn();

        param[i] = orig;

        float numerical_grad = (loss_plus[0] - loss_minus[0]) / (2.0f * FD_EPS);
        float analytical_grad = param.grad()[i];

        if (!approx(numerical_grad, analytical_grad, tol)) {
            std::printf("  gradient mismatch at [%zu]: numerical=%.6f analytical=%.6f\n",
                        i, numerical_grad, analytical_grad);
            return false;
        }
    }
    return true;
}

void test_add_backward() {
    std::mt19937 rng(42);
    TensorT a(dynamic_shape{{4}});
    TensorT b(dynamic_shape{{4}});
    fill_random(a, rng);
    fill_random(b, rng);

    a.set_requires_grad(true);
    b.set_requires_grad(true);
    a.zero_grad();
    b.zero_grad();

    ops::add<T, S, A> op(a, b);
    auto result = op.forward();

    // Use sum as loss
    float loss = 0;
    for (size_t i = 0; i < result.total_size(); ++i) loss += result[i];

    // Gradient of sum w.r.t. output = all ones
    TensorT grad_out(dynamic_shape{{4}});
    for (size_t i = 0; i < 4; ++i) grad_out[i] = 1.0f;

    op.backward(grad_out);

    // For add: gradient should be all 1s for both inputs
    for (size_t i = 0; i < 4; ++i) {
        assert(approx(a.grad()[i], 1.0f));
        assert(approx(b.grad()[i], 1.0f));
    }
}

void test_elementwise_mul_backward() {
    std::mt19937 rng(42);
    TensorT a(dynamic_shape{{4}});
    TensorT b(dynamic_shape{{4}});
    fill_random(a, rng);
    fill_random(b, rng);

    a.set_requires_grad(true);
    b.set_requires_grad(true);
    a.zero_grad();
    b.zero_grad();

    // Analytical backward
    ops::elementwise_mul<T, S, A> op(a, b);
    auto result = op.forward();

    TensorT grad_out(dynamic_shape{{4}});
    for (size_t i = 0; i < 4; ++i) grad_out[i] = 1.0f;
    op.backward(grad_out);

    // Numerical check
    for (size_t i = 0; i < 4; ++i) {
        // d(a*b)/da = b
        assert(approx(a.grad()[i], b[i]));
        // d(a*b)/db = a
        assert(approx(b.grad()[i], a[i]));
    }
}

void test_matmul_backward() {
    std::mt19937 rng(42);
    size_t M = 2, K = 3, N = 2;

    TensorT A(dynamic_shape{{M, K}});
    TensorT B(dynamic_shape{{K, N}});
    fill_random(A, rng);
    fill_random(B, rng);

    A.set_requires_grad(true);
    B.set_requires_grad(true);

    // Compute analytical gradient
    A.zero_grad();
    B.zero_grad();

    ops::matmul<T, S, ::A> op(A, B, M, K, N);
    auto C = op.forward();

    TensorT grad_out(dynamic_shape{{M, N}});
    for (size_t i = 0; i < M * N; ++i) grad_out[i] = 1.0f;
    op.backward(grad_out);

    // Numerical gradient for A
    for (size_t idx = 0; idx < M * K; ++idx) {
        float orig = A[idx];

        A[idx] = orig + FD_EPS;
        ops::matmul<T, S, ::A> op_plus(A, B, M, K, N);
        auto C_plus = op_plus.forward();
        float loss_plus = 0;
        for (size_t i = 0; i < C_plus.total_size(); ++i) loss_plus += C_plus[i];

        A[idx] = orig - FD_EPS;
        ops::matmul<T, S, ::A> op_minus(A, B, M, K, N);
        auto C_minus = op_minus.forward();
        float loss_minus = 0;
        for (size_t i = 0; i < C_minus.total_size(); ++i) loss_minus += C_minus[i];

        A[idx] = orig;

        float numerical = (loss_plus - loss_minus) / (2.0f * FD_EPS);
        assert(approx(A.grad()[idx], numerical));
    }
}

void test_softmax_backward() {
    std::mt19937 rng(42);
    size_t cols = 4;
    TensorT x(dynamic_shape{{1, cols}});
    fill_random(x, rng);
    x.set_requires_grad(true);
    x.zero_grad();

    ops::softmax<T, S, A> op(x, 1, cols);
    auto p = op.forward();

    TensorT grad_out(dynamic_shape{{1, cols}});
    for (size_t i = 0; i < cols; ++i) grad_out[i] = 1.0f;
    op.backward(grad_out);

    // Numerical check
    for (size_t idx = 0; idx < cols; ++idx) {
        float orig = x[idx];

        x[idx] = orig + FD_EPS;
        ops::softmax<T, S, A> op_plus(x, 1, cols);
        auto p_plus = op_plus.forward();
        float loss_plus = 0;
        for (size_t i = 0; i < cols; ++i) loss_plus += p_plus[i];

        x[idx] = orig - FD_EPS;
        ops::softmax<T, S, A> op_minus(x, 1, cols);
        auto p_minus = op_minus.forward();
        float loss_minus = 0;
        for (size_t i = 0; i < cols; ++i) loss_minus += p_minus[i];

        x[idx] = orig;

        float numerical = (loss_plus - loss_minus) / (2.0f * FD_EPS);
        // softmax sums to 1, so d(sum)/dx should be ~0
        assert(approx(x.grad()[idx], numerical, 1e-3f));
    }
}

void test_rms_norm_backward() {
    std::mt19937 rng(42);
    size_t h = 4;
    TensorT x(dynamic_shape{{h}});
    TensorT gamma(dynamic_shape{{h}});
    fill_random(x, rng);
    for (size_t i = 0; i < h; ++i) gamma[i] = 1.0f;

    x.set_requires_grad(true);
    gamma.set_requires_grad(true);
    x.zero_grad();
    gamma.zero_grad();

    ops::rms_norm<T, S, A> op(x, gamma, h);
    auto y = op.forward();

    TensorT grad_out(dynamic_shape{{h}});
    for (size_t i = 0; i < h; ++i) grad_out[i] = 1.0f;
    op.backward(grad_out);

    // Numerical check for x
    for (size_t idx = 0; idx < h; ++idx) {
        float orig = x[idx];

        x[idx] = orig + FD_EPS;
        ops::rms_norm<T, S, A> op_plus(x, gamma, h);
        auto y_plus = op_plus.forward();
        float loss_plus = 0;
        for (size_t i = 0; i < h; ++i) loss_plus += y_plus[i];

        x[idx] = orig - FD_EPS;
        ops::rms_norm<T, S, A> op_minus(x, gamma, h);
        auto y_minus = op_minus.forward();
        float loss_minus = 0;
        for (size_t i = 0; i < h; ++i) loss_minus += y_minus[i];

        x[idx] = orig;

        float numerical = (loss_plus - loss_minus) / (2.0f * FD_EPS);
        assert(approx(x.grad()[idx], numerical, 1e-2f));
    }
}

void test_swish_backward() {
    std::mt19937 rng(42);
    size_t n = 4;
    TensorT x(dynamic_shape{{n}});
    fill_random(x, rng);
    x.set_requires_grad(true);
    x.zero_grad();

    ops::swish<T, S, A> op(x);
    auto y = op.forward();

    TensorT grad_out(dynamic_shape{{n}});
    for (size_t i = 0; i < n; ++i) grad_out[i] = 1.0f;
    op.backward(grad_out);

    for (size_t idx = 0; idx < n; ++idx) {
        float orig = x[idx];

        x[idx] = orig + FD_EPS;
        ops::swish<T, S, A> op_plus(x);
        auto y_plus = op_plus.forward();
        float loss_plus = 0;
        for (size_t i = 0; i < n; ++i) loss_plus += y_plus[i];

        x[idx] = orig - FD_EPS;
        ops::swish<T, S, A> op_minus(x);
        auto y_minus = op_minus.forward();
        float loss_minus = 0;
        for (size_t i = 0; i < n; ++i) loss_minus += y_minus[i];

        x[idx] = orig;

        float numerical = (loss_plus - loss_minus) / (2.0f * FD_EPS);
        assert(approx(x.grad()[idx], numerical));
    }
}

void test_rope_backward() {
    std::mt19937 rng(42);
    size_t seq = 2, hdim = 4;
    TensorT x(dynamic_shape{{seq, hdim}});
    fill_random(x, rng);
    x.set_requires_grad(true);
    x.zero_grad();

    ops::rope<T, S, A> op(x, seq, hdim);
    auto y = op.forward();

    TensorT grad_out(dynamic_shape{{seq, hdim}});
    for (size_t i = 0; i < seq * hdim; ++i) grad_out[i] = 1.0f;
    op.backward(grad_out);

    for (size_t idx = 0; idx < seq * hdim; ++idx) {
        float orig = x[idx];

        x[idx] = orig + FD_EPS;
        ops::rope<T, S, A> op_plus(x, seq, hdim);
        auto y_plus = op_plus.forward();
        float loss_plus = 0;
        for (size_t i = 0; i < y_plus.total_size(); ++i) loss_plus += y_plus[i];

        x[idx] = orig - FD_EPS;
        ops::rope<T, S, A> op_minus(x, seq, hdim);
        auto y_minus = op_minus.forward();
        float loss_minus = 0;
        for (size_t i = 0; i < y_minus.total_size(); ++i) loss_minus += y_minus[i];

        x[idx] = orig;

        float numerical = (loss_plus - loss_minus) / (2.0f * FD_EPS);
        assert(approx(x.grad()[idx], numerical));
    }
}

void test_cross_entropy_backward() {
    std::mt19937 rng(42);
    size_t batch = 1, vocab = 4;

    TensorT logits(dynamic_shape{{batch, vocab}});
    fill_random(logits, rng);
    logits.set_requires_grad(true);
    logits.zero_grad();

    std::vector<int> targets = {2};

    ops::cross_entropy_loss<T, S, A> op(logits, targets, batch, vocab);
    auto loss = op.forward();

    // backward of cross_entropy_loss expects grad_output = 1.0 (scalar loss)
    TensorT grad_out(dynamic_shape{{1}}, {1.0f});
    op.backward(grad_out);

    // Numerical check
    for (size_t idx = 0; idx < batch * vocab; ++idx) {
        float orig = logits[idx];

        logits[idx] = orig + FD_EPS;
        ops::cross_entropy_loss<T, S, A> op_plus(logits, targets, batch, vocab);
        auto loss_plus = op_plus.forward();

        logits[idx] = orig - FD_EPS;
        ops::cross_entropy_loss<T, S, A> op_minus(logits, targets, batch, vocab);
        auto loss_minus = op_minus.forward();

        logits[idx] = orig;

        float numerical = (loss_plus[0] - loss_minus[0]) / (2.0f * FD_EPS);
        assert(approx(logits.grad()[idx], numerical, 1e-3f));
    }
}

void test_linear_backward() {
    std::mt19937 rng(42);
    size_t batch = 2, in_f = 3, out_f = 2;

    TensorT x(dynamic_shape{{batch, in_f}});
    TensorT W(dynamic_shape{{out_f, in_f}});
    fill_random(x, rng);
    fill_random(W, rng);

    x.set_requires_grad(true);
    W.set_requires_grad(true);
    x.zero_grad();
    W.zero_grad();

    ops::linear<T, S, A> op(x, W, nullptr, batch, in_f, out_f);
    auto y = op.forward();

    TensorT grad_out(dynamic_shape{{batch, out_f}});
    for (size_t i = 0; i < batch * out_f; ++i) grad_out[i] = 1.0f;
    op.backward(grad_out);

    // Check W gradient numerically
    for (size_t idx = 0; idx < out_f * in_f; ++idx) {
        float orig = W[idx];

        W[idx] = orig + FD_EPS;
        ops::linear<T, S, A> op_plus(x, W, nullptr, batch, in_f, out_f);
        auto y_plus = op_plus.forward();
        float loss_plus = 0;
        for (size_t i = 0; i < y_plus.total_size(); ++i) loss_plus += y_plus[i];

        W[idx] = orig - FD_EPS;
        ops::linear<T, S, A> op_minus(x, W, nullptr, batch, in_f, out_f);
        auto y_minus = op_minus.forward();
        float loss_minus = 0;
        for (size_t i = 0; i < y_minus.total_size(); ++i) loss_minus += y_minus[i];

        W[idx] = orig;

        float numerical = (loss_plus - loss_minus) / (2.0f * FD_EPS);
        assert(approx(W.grad()[idx], numerical));
    }
}

int main() {
    test_add_backward();
    test_elementwise_mul_backward();
    test_matmul_backward();
    test_softmax_backward();
    test_rms_norm_backward();
    test_swish_backward();
    test_rope_backward();
    test_cross_entropy_backward();
    test_linear_backward();

    std::printf("test_ops_backward: all tests passed\n");
    return 0;
}
