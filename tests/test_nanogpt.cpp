#include <nabla/ops.hpp>
#include <nabla/training.hpp>
#include <cassert>
#include <cmath>
#include <cstdio>
#include <random>

using namespace nabla;

using T = float;
using S = dynamic_shape;
using A = std::allocator<float>;

constexpr float FD_EPS = 1e-4f;
constexpr float TOL = 1e-3f;

bool approx(float a, float b, float tol = TOL) {
    return std::fabs(a - b) < tol;
}

void fill_random(tensor& t, std::mt19937& rng) {
    std::uniform_real_distribution<float> dist(-0.5f, 0.5f);
    for (size_t i = 0; i < t.total_size(); ++i)
        t[i] = dist(rng);
}


// ============================================================================
// LAYER_NORM TESTS
// ============================================================================

void test_layer_norm_forward() {
    tensor x(dynamic_shape{{1, 4}}, {1.0f, 2.0f, 3.0f, 4.0f});
    tensor gamma(dynamic_shape{{4}}, {1.0f, 1.0f, 1.0f, 1.0f});
    tensor beta(dynamic_shape{{4}}, {0.0f, 0.0f, 0.0f, 0.0f});

    ops::layer_norm<T, S, A> op(x, gamma, &beta, 1, 4);
    auto y = op.forward();

    float mean = 2.5f;
    float var = 1.25f;
    float rstd = 1.0f / std::sqrt(var + 1e-5f);

    assert(approx(y[0], (1.0f - mean) * rstd, 1e-4f));
    assert(approx(y[1], (2.0f - mean) * rstd, 1e-4f));
    assert(approx(y[2], (3.0f - mean) * rstd, 1e-4f));
    assert(approx(y[3], (4.0f - mean) * rstd, 1e-4f));

    float out_mean = (y[0] + y[1] + y[2] + y[3]) / 4.0f;
    assert(approx(out_mean, 0.0f, 1e-4f));
}

void test_layer_norm_backward() {
    std::mt19937 rng(42);
    size_t batch = 2, h = 4;

    tensor x(dynamic_shape{{batch, h}});
    tensor gamma(dynamic_shape{{h}});
    fill_random(x, rng);
    for (size_t i = 0; i < h; ++i) gamma[i] = 1.0f;

    x.set_requires_grad(true);
    gamma.set_requires_grad(true);
    x.zero_grad();
    gamma.zero_grad();

    ops::layer_norm<T, S, A> op(x, gamma, nullptr, batch, h);
    auto y = op.forward();

    tensor grad_out(dynamic_shape{{batch, h}});
    for (size_t i = 0; i < batch * h; ++i) grad_out[i] = 1.0f;
    op.backward(grad_out);

    for (size_t idx = 0; idx < batch * h; ++idx) {
        float orig = x[idx];

        x[idx] = orig + FD_EPS;
        ops::layer_norm<T, S, A> op_plus(x, gamma, nullptr, batch, h);
        auto y_plus = op_plus.forward();
        float loss_plus = 0;
        for (size_t i = 0; i < y_plus.total_size(); ++i) loss_plus += y_plus[i];

        x[idx] = orig - FD_EPS;
        ops::layer_norm<T, S, A> op_minus(x, gamma, nullptr, batch, h);
        auto y_minus = op_minus.forward();
        float loss_minus = 0;
        for (size_t i = 0; i < y_minus.total_size(); ++i) loss_minus += y_minus[i];

        x[idx] = orig;

        float numerical = (loss_plus - loss_minus) / (2.0f * FD_EPS);
        assert(approx(x.grad()[idx], numerical, 1e-2f));
    }
}


// ============================================================================
// GELU TESTS
// ============================================================================

void test_gelu_forward() {
    tensor x(dynamic_shape{{3}}, {0.0f, 1.0f, -1.0f});

    ops::gelu<T, S, A> op(x);
    auto y = op.forward();

    assert(approx(y[0], 0.0f, 1e-4f));
    assert(approx(y[1], 0.8412f, 1e-3f));
    assert(approx(y[2], -0.1588f, 1e-3f));
}

void test_gelu_backward() {
    std::mt19937 rng(42);
    size_t n = 4;
    tensor x(dynamic_shape{{n}});
    fill_random(x, rng);
    x.set_requires_grad(true);
    x.zero_grad();

    ops::gelu<T, S, A> op(x);
    auto y = op.forward();

    tensor grad_out(dynamic_shape{{n}});
    for (size_t i = 0; i < n; ++i) grad_out[i] = 1.0f;
    op.backward(grad_out);

    for (size_t idx = 0; idx < n; ++idx) {
        float orig = x[idx];

        x[idx] = orig + FD_EPS;
        ops::gelu<T, S, A> op_plus(x);
        auto y_plus = op_plus.forward();
        float loss_plus = 0;
        for (size_t i = 0; i < n; ++i) loss_plus += y_plus[i];

        x[idx] = orig - FD_EPS;
        ops::gelu<T, S, A> op_minus(x);
        auto y_minus = op_minus.forward();
        float loss_minus = 0;
        for (size_t i = 0; i < n; ++i) loss_minus += y_minus[i];

        x[idx] = orig;

        float numerical = (loss_plus - loss_minus) / (2.0f * FD_EPS);
        assert(approx(x.grad()[idx], numerical));
    }
}


// ============================================================================
// DROPOUT TESTS
// ============================================================================

void test_dropout_eval() {
    tensor x(dynamic_shape{{4}}, {1.0f, 2.0f, 3.0f, 4.0f});

    ops::dropout<T, S, A> op(x, 0.5f, false);
    auto y = op.forward();

    for (size_t i = 0; i < 4; ++i)
        assert(approx(y[i], x[i]));
}

void test_dropout_train() {
    tensor x(dynamic_shape{{1000}});
    for (size_t i = 0; i < 1000; ++i) x[i] = 1.0f;

    ops::dropout<T, S, A> op(x, 0.5f, true, uint64_t{42});
    auto y = op.forward();

    size_t non_zero = 0;
    for (size_t i = 0; i < 1000; ++i)
        if (y[i] != 0.0f) non_zero++;

    assert(non_zero > 350 && non_zero < 650);

    for (size_t i = 0; i < 1000; ++i) {
        if (y[i] != 0.0f)
            assert(approx(y[i], 2.0f, 0.01f));
    }
}

void test_dropout_with_rng() {
    tensor x(dynamic_shape{{100}});
    for (size_t i = 0; i < 100; ++i) x[i] = 1.0f;

    std::mt19937 rng(123);
    ops::dropout<T, S, A, std::mt19937> op(x, 0.3f, true, rng);
    auto y = op.forward();

    size_t non_zero = 0;
    for (size_t i = 0; i < 100; ++i)
        if (y[i] != 0.0f) non_zero++;

    assert(non_zero > 40 && non_zero < 95);
}


// ============================================================================
// AUTOGRAD CHAIN TESTS
// ============================================================================

void test_autograd_chain() {
    std::mt19937 rng(42);
    tensor x(dynamic_shape{{1, 2}}, {1.0f, 2.0f});
    tensor W(dynamic_shape{{3, 2}});
    fill_random(W, rng);

    x.set_requires_grad(true);
    W.set_requires_grad(true);

    auto h = linear_forward(x, W, static_cast<tensor*>(nullptr),
                             size_t{1}, size_t{2}, size_t{3});
    auto a = gelu_forward(h);

    tensor ones(dynamic_shape{{1, 3}}, {1.0f, 1.0f, 1.0f});
    a.set_requires_grad(true);
    ones.set_requires_grad(false);

    float loss_val = 0.0f;
    for (size_t i = 0; i < a.total_size(); ++i)
        loss_val += a[i];

    for (size_t idx = 0; idx < W.total_size(); ++idx) {
        float orig = W[idx];

        W[idx] = orig + FD_EPS;
        auto h_p = linear_forward(x, W, static_cast<tensor*>(nullptr),
                                   size_t{1}, size_t{2}, size_t{3});
        auto a_p = gelu_forward(h_p);
        float loss_plus = 0;
        for (size_t i = 0; i < a_p.total_size(); ++i) loss_plus += a_p[i];

        W[idx] = orig - FD_EPS;
        auto h_m = linear_forward(x, W, static_cast<tensor*>(nullptr),
                                   size_t{1}, size_t{2}, size_t{3});
        auto a_m = gelu_forward(h_m);
        float loss_minus = 0;
        for (size_t i = 0; i < a_m.total_size(); ++i) loss_minus += a_m[i];

        W[idx] = orig;

        float numerical = (loss_plus - loss_minus) / (2.0f * FD_EPS);

        W.zero_grad();
        x.zero_grad();

        auto h2 = linear_forward(x, W, static_cast<tensor*>(nullptr),
                                  size_t{1}, size_t{2}, size_t{3});
        ops::gelu<T, S, A> gelu_op(h2);
        auto a2 = gelu_op.forward();

        h2.set_requires_grad(true);
        tensor grad_a(dynamic_shape{{1, 3}});
        for (size_t i = 0; i < 3; ++i) grad_a[i] = 1.0f;
        gelu_op.backward(grad_a);

        ops::linear<T, S, A> lin_op(x, W, nullptr, 1, 2, 3);
        lin_op.forward();
        tensor grad_h(dynamic_shape{{1, 3}});
        for (size_t i = 0; i < 3; ++i) grad_h[i] = h2.grad_data()[i];
        lin_op.backward(grad_h);

        assert(approx(W.grad()[idx], numerical, 1e-2f));
    }
}

void test_autograd_residual() {
    tensor x(dynamic_shape{{1, 2}}, {0.5f, -0.3f});
    tensor W(dynamic_shape{{2, 2}}, {0.1f, 0.2f, -0.1f, 0.3f});
    x.set_requires_grad(true);
    W.set_requires_grad(true);

    for (size_t idx = 0; idx < x.total_size(); ++idx) {
        float orig = x[idx];

        x[idx] = orig + FD_EPS;
        auto h_p = linear_forward(x, W, static_cast<tensor*>(nullptr),
                                   size_t{1}, size_t{2}, size_t{2});
        auto out_p = add_forward(x, h_p);
        float loss_plus = 0;
        for (size_t i = 0; i < out_p.total_size(); ++i) loss_plus += out_p[i];

        x[idx] = orig - FD_EPS;
        auto h_m = linear_forward(x, W, static_cast<tensor*>(nullptr),
                                   size_t{1}, size_t{2}, size_t{2});
        auto out_m = add_forward(x, h_m);
        float loss_minus = 0;
        for (size_t i = 0; i < out_m.total_size(); ++i) loss_minus += out_m[i];

        x[idx] = orig;

        float numerical = (loss_plus - loss_minus) / (2.0f * FD_EPS);

        x.zero_grad();
        W.zero_grad();

        auto h = linear_forward(x, W, static_cast<tensor*>(nullptr),
                                 size_t{1}, size_t{2}, size_t{2});
        ops::add<T, S, A> add_op(x, h);
        auto out = add_op.forward();

        h.set_requires_grad(true);
        tensor grad_out(dynamic_shape{{1, 2}});
        for (size_t i = 0; i < 2; ++i) grad_out[i] = 1.0f;
        add_op.backward(grad_out);

        ops::linear<T, S, A> lin_op(x, W, nullptr, 1, 2, 2);
        lin_op.forward();
        tensor grad_h(dynamic_shape{{1, 2}});
        for (size_t i = 0; i < 2; ++i) grad_h[i] = h.grad_data()[i];
        lin_op.backward(grad_h);

        assert(approx(x.grad()[idx], numerical, 1e-2f));
    }
}


int main() {
    test_layer_norm_forward();
    test_layer_norm_backward();
    test_gelu_forward();
    test_gelu_backward();
    test_dropout_eval();
    test_dropout_train();
    test_dropout_with_rng();
    test_autograd_chain();
    test_autograd_residual();

    std::printf("test_nanogpt: all tests passed\n");
    return 0;
}
