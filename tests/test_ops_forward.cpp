#include <nabla/ops.hpp>
#include <cassert>
#include <cmath>
#include <cstdio>

using namespace nabla;

constexpr float EPS = 1e-5f;

bool approx(float a, float b, float tol = EPS) {
    return std::fabs(a - b) < tol;
}

void test_add() {
    tensor a(dynamic_shape{{3}}, {1.0f, 2.0f, 3.0f});
    tensor b(dynamic_shape{{3}}, {4.0f, 5.0f, 6.0f});

    ops::add<float, dynamic_shape, std::allocator<float>> op(a, b);
    auto c = op.forward();

    assert(approx(c[0], 5.0f));
    assert(approx(c[1], 7.0f));
    assert(approx(c[2], 9.0f));
}

void test_elementwise_mul() {
    tensor a(dynamic_shape{{2}}, {2.0f, 3.0f});
    tensor b(dynamic_shape{{2}}, {4.0f, 5.0f});

    ops::elementwise_mul<float, dynamic_shape, std::allocator<float>> op(a, b);
    auto c = op.forward();

    assert(approx(c[0], 8.0f));
    assert(approx(c[1], 15.0f));
}

void test_matmul() {
    // 2x3 @ 3x2 = 2x2
    tensor A(dynamic_shape{{2, 3}}, {1.0f, 2.0f, 3.0f,
                                      4.0f, 5.0f, 6.0f});
    tensor B(dynamic_shape{{3, 2}}, {7.0f, 8.0f,
                                      9.0f, 10.0f,
                                      11.0f, 12.0f});

    ops::matmul<float, dynamic_shape, std::allocator<float>> op(A, B, 2, 3, 2);
    auto C = op.forward();

    // C[0,0] = 1*7 + 2*9 + 3*11 = 7+18+33 = 58
    // C[0,1] = 1*8 + 2*10 + 3*12 = 8+20+36 = 64
    // C[1,0] = 4*7 + 5*9 + 6*11 = 28+45+66 = 139
    // C[1,1] = 4*8 + 5*10 + 6*12 = 32+50+72 = 154
    assert(approx(C[0], 58.0f));
    assert(approx(C[1], 64.0f));
    assert(approx(C[2], 139.0f));
    assert(approx(C[3], 154.0f));
}

void test_matmul_identity() {
    tensor A(dynamic_shape{{2, 2}}, {3.0f, 7.0f, 1.0f, 5.0f});
    tensor I(dynamic_shape{{2, 2}}, {1.0f, 0.0f, 0.0f, 1.0f});

    ops::matmul<float, dynamic_shape, std::allocator<float>> op(A, I, 2, 2, 2);
    auto C = op.forward();

    assert(approx(C[0], 3.0f));
    assert(approx(C[1], 7.0f));
    assert(approx(C[2], 1.0f));
    assert(approx(C[3], 5.0f));
}

void test_softmax() {
    tensor x(dynamic_shape{{1, 3}}, {1.0f, 2.0f, 3.0f});

    ops::softmax<float, dynamic_shape, std::allocator<float>> op(x, 1, 3);
    auto p = op.forward();

    // Check sums to 1
    float sum = p[0] + p[1] + p[2];
    assert(approx(sum, 1.0f));

    // Check ordering: p[2] > p[1] > p[0]
    assert(p[2] > p[1]);
    assert(p[1] > p[0]);

    // Known values: softmax([1,2,3])
    float e1 = std::exp(1.0f), e2 = std::exp(2.0f), e3 = std::exp(3.0f);
    float total = e1 + e2 + e3;
    assert(approx(p[0], e1 / total));
    assert(approx(p[1], e2 / total));
    assert(approx(p[2], e3 / total));
}

void test_rms_norm() {
    tensor x(dynamic_shape{{4}}, {1.0f, 2.0f, 3.0f, 4.0f});
    tensor gamma(dynamic_shape{{4}}, {1.0f, 1.0f, 1.0f, 1.0f});

    ops::rms_norm<float, dynamic_shape, std::allocator<float>> op(x, gamma, 4);
    auto y = op.forward();

    // rms = sqrt((1+4+9+16)/4 + 1e-6) = sqrt(7.5 + 1e-6) ≈ 2.7386
    float rms = std::sqrt(30.0f / 4.0f + 1e-6f);
    assert(approx(y[0], 1.0f / rms, 1e-4f));
    assert(approx(y[1], 2.0f / rms, 1e-4f));
    assert(approx(y[2], 3.0f / rms, 1e-4f));
    assert(approx(y[3], 4.0f / rms, 1e-4f));
}

void test_swish() {
    tensor x(dynamic_shape{{3}}, {0.0f, 1.0f, -1.0f});

    ops::swish<float, dynamic_shape, std::allocator<float>> op(x);
    auto y = op.forward();

    // swish(x) = x * sigmoid(x)
    auto sigmoid = [](float v) { return 1.0f / (1.0f + std::exp(-v)); };
    assert(approx(y[0], 0.0f * sigmoid(0.0f)));
    assert(approx(y[1], 1.0f * sigmoid(1.0f)));
    assert(approx(y[2], -1.0f * sigmoid(-1.0f)));
}

void test_rope() {
    // At pos=0, theta=0, so cos=1, sin=0 => no rotation
    tensor x(dynamic_shape{{1, 4}}, {1.0f, 2.0f, 3.0f, 4.0f});

    ops::rope<float, dynamic_shape, std::allocator<float>> op(x, 1, 4);
    auto y = op.forward();

    // At pos=0: theta = 0 * freq = 0 for all k
    // cos(0) = 1, sin(0) = 0
    // y[0] = 1*1 - 2*0 = 1, y[1] = 1*0 + 2*1 = 2
    // y[2] = 3*1 - 4*0 = 3, y[3] = 3*0 + 4*1 = 4
    assert(approx(y[0], 1.0f));
    assert(approx(y[1], 2.0f));
    assert(approx(y[2], 3.0f));
    assert(approx(y[3], 4.0f));
}

void test_embedding() {
    // vocab=3, hidden=2
    tensor table(dynamic_shape{{3, 2}}, {
        0.1f, 0.2f,   // token 0
        0.3f, 0.4f,   // token 1
        0.5f, 0.6f    // token 2
    });
    std::vector<int> indices = {2, 0, 1};

    ops::embedding<float, dynamic_shape, std::allocator<float>> op(table, indices, 2);
    auto y = op.forward();

    // Should look up rows 2, 0, 1
    assert(approx(y[0], 0.5f)); assert(approx(y[1], 0.6f));
    assert(approx(y[2], 0.1f)); assert(approx(y[3], 0.2f));
    assert(approx(y[4], 0.3f)); assert(approx(y[5], 0.4f));
}

void test_cross_entropy_loss() {
    // batch=1, vocab=3, logits=[1, 2, 3], target=2
    tensor logits(dynamic_shape{{1, 3}}, {1.0f, 2.0f, 3.0f});
    std::vector<int> targets = {2};

    ops::cross_entropy_loss<float, dynamic_shape, std::allocator<float>> op(logits, targets, 1, 3);
    auto loss = op.forward();

    // softmax([1,2,3])[2] = exp(3) / (exp(1)+exp(2)+exp(3))
    float e1 = std::exp(1.0f), e2 = std::exp(2.0f), e3 = std::exp(3.0f);
    float p_target = e3 / (e1 + e2 + e3);
    float expected_loss = -std::log(p_target + 1e-10f);
    assert(approx(loss[0], expected_loss, 1e-4f));
}

void test_linear() {
    // batch=1, in=2, out=2
    // W = [[1, 2], [3, 4]] (stored as [out, in])
    // x = [5, 6]
    // y = x @ W^T = [5*1+6*2, 5*3+6*4] = [17, 39]
    tensor x(dynamic_shape{{1, 2}}, {5.0f, 6.0f});
    tensor W(dynamic_shape{{2, 2}}, {1.0f, 2.0f, 3.0f, 4.0f});

    ops::linear<float, dynamic_shape, std::allocator<float>> op(x, W, nullptr, 1, 2, 2);
    auto y = op.forward();

    assert(approx(y[0], 17.0f));
    assert(approx(y[1], 39.0f));
}

int main() {
    test_add();
    test_elementwise_mul();
    test_matmul();
    test_matmul_identity();
    test_softmax();
    test_rms_norm();
    test_swish();
    test_rope();
    test_embedding();
    test_cross_entropy_loss();
    test_linear();

    std::printf("test_ops_forward: all tests passed\n");
    return 0;
}
