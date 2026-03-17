#include <nabla/nabla.hpp>
#include <cstdio>
#include <random>

using namespace nabla;

int main() {
    std::printf("=== Nabla Basic Operations ===\n\n");

    // Tensor creation
    tensor a(dynamic_shape{{2, 3}}, {1.0f, 2.0f, 3.0f,
                                      4.0f, 5.0f, 6.0f});
    std::printf("Tensor a (2x3):\n");
    for (size_t i = 0; i < 2; ++i) {
        for (size_t j = 0; j < 3; ++j)
            std::printf("  %.1f", a(i, j));
        std::printf("\n");
    }

    // Fill a tensor
    tensor b(dynamic_shape{{2, 3}});
    for (size_t i = 0; i < b.total_size(); ++i) b[i] = static_cast<float>(i + 1) * 0.1f;
    std::printf("\nTensor b (2x3):\n");
    for (size_t i = 0; i < 2; ++i) {
        for (size_t j = 0; j < 3; ++j)
            std::printf("  %.1f", b(i, j));
        std::printf("\n");
    }

    // Elementwise multiply
    auto c = multiply(execution::seq, a, b);
    std::printf("\na * b (elementwise):\n");
    for (size_t i = 0; i < c.total_size(); ++i)
        std::printf("  %.2f", c[i]);
    std::printf("\n");

    // Matmul: 2x3 @ 3x2
    tensor W(dynamic_shape{{3, 2}}, {1.0f, 0.0f,
                                      0.0f, 1.0f,
                                      1.0f, 1.0f});
    ops::matmul<float, dynamic_shape, std::allocator<float>> mm(a, W, 2, 3, 2);
    auto result = mm.forward();
    std::printf("\nMatmul a @ W (2x3 @ 3x2 = 2x2):\n");
    for (size_t i = 0; i < 2; ++i) {
        for (size_t j = 0; j < 2; ++j)
            std::printf("  %.1f", result(i, j));
        std::printf("\n");
    }

    // Softmax
    tensor logits(dynamic_shape{{1, 4}}, {1.0f, 2.0f, 3.0f, 4.0f});
    ops::softmax<float, dynamic_shape, std::allocator<float>> sm(logits, 1, 4);
    auto probs = sm.forward();
    std::printf("\nSoftmax([1, 2, 3, 4]):\n");
    for (size_t i = 0; i < 4; ++i)
        std::printf("  %.4f", probs[i]);
    std::printf("\n");

    std::printf("\nDone.\n");
    return 0;
}
