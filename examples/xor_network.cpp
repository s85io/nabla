#include <nabla/ops.hpp>
#include <cstdio>
#include <cmath>
#include <random>

using namespace nabla;
using T = float;
using S = dynamic_shape;
using A = std::allocator<float>;

int main() {
    std::printf("=== XOR Network Training ===\n\n");

    // XOR dataset: 4 examples, 2 inputs
    // [0,0]->0, [0,1]->1, [1,0]->1, [1,1]->0
    float X_data[] = {0.0f, 0.0f,  0.0f, 1.0f,  1.0f, 0.0f,  1.0f, 1.0f};
    float Y_data[] = {0.0f, 1.0f, 1.0f, 0.0f};

    std::mt19937 rng(42);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);

    // Network: 2 -> 4 (linear + swish) -> 1 (linear + sigmoid)
    // W1: [4, 2], b1: [4]
    // W2: [1, 4], b2: [1]

    tensor W1(dynamic_shape{{4, 2}});
    tensor b1(dynamic_shape{{4}});
    tensor W2(dynamic_shape{{1, 4}});
    tensor b2(dynamic_shape{{1}});

    // Xavier init
    for (size_t i = 0; i < W1.total_size(); ++i) W1[i] = dist(rng) * 0.7f;
    for (size_t i = 0; i < b1.total_size(); ++i) b1[i] = 0.0f;
    for (size_t i = 0; i < W2.total_size(); ++i) W2[i] = dist(rng) * 0.5f;
    for (size_t i = 0; i < b2.total_size(); ++i) b2[i] = 0.0f;

    W1.set_requires_grad(true);
    b1.set_requires_grad(true);
    W2.set_requires_grad(true);
    b2.set_requires_grad(true);

    float lr = 0.5f;

    for (int epoch = 0; epoch < 2000; ++epoch) {
        float total_loss = 0.0f;

        for (int sample = 0; sample < 4; ++sample) {
            // Zero gradients
            W1.zero_grad();
            b1.zero_grad();
            W2.zero_grad();
            b2.zero_grad();

            // Input: [1, 2]
            tensor x(dynamic_shape{{1, 2}}, {X_data[sample * 2], X_data[sample * 2 + 1]});
            float target = Y_data[sample];

            // Layer 1: hidden = swish(x @ W1^T + b1)
            ops::linear<T, S, A> layer1(x, W1, &b1, 1, 2, 4);
            auto h_pre = layer1.forward();

            ops::swish<T, S, A> act1(h_pre);
            auto h = act1.forward();

            // Layer 2: out = sigmoid(h @ W2^T + b2)
            ops::linear<T, S, A> layer2(h, W2, &b2, 1, 4, 1);
            auto out_pre = layer2.forward();

            // Sigmoid
            float out = 1.0f / (1.0f + std::exp(-out_pre[0]));

            // MSE loss: (out - target)^2
            float loss = (out - target) * (out - target);
            total_loss += loss;

            // Manual backward: d_loss/d_out_pre = 2*(out - target) * out * (1 - out)
            float d_out_pre = 2.0f * (out - target) * out * (1.0f - out);

            tensor grad_l2(dynamic_shape{{1, 1}}, {d_out_pre});

            // Backward through layer2
            out_pre.set_requires_grad(true);
            h.set_requires_grad(true);
            layer2.backward(grad_l2);

            // Backward through swish
            // h has gradients from layer2 backward via input
            // We need to manually create grad for h_pre from h's grad
            tensor grad_h(dynamic_shape{{1, 4}});
            for (size_t i = 0; i < 4; ++i) grad_h[i] = h.grad_data()[i];

            h_pre.set_requires_grad(true);
            act1.backward(grad_h);

            // Backward through layer1
            tensor grad_h_pre(dynamic_shape{{1, 4}});
            for (size_t i = 0; i < 4; ++i) grad_h_pre[i] = h_pre.grad_data()[i];

            x.set_requires_grad(true);
            layer1.backward(grad_h_pre);

            // SGD update
            for (size_t i = 0; i < W1.total_size(); ++i)
                W1[i] -= lr * W1.grad()[i];
            for (size_t i = 0; i < b1.total_size(); ++i)
                b1[i] -= lr * b1.grad()[i];
            for (size_t i = 0; i < W2.total_size(); ++i)
                W2[i] -= lr * W2.grad()[i];
            for (size_t i = 0; i < b2.total_size(); ++i)
                b2[i] -= lr * b2.grad()[i];
        }

        if (epoch % 200 == 0) {
            std::printf("Epoch %4d  loss: %.6f\n", epoch, total_loss / 4.0f);
        }
    }

    // Final predictions
    std::printf("\nFinal predictions:\n");
    for (int sample = 0; sample < 4; ++sample) {
        tensor x(dynamic_shape{{1, 2}}, {X_data[sample * 2], X_data[sample * 2 + 1]});

        ops::linear<T, S, A> layer1(x, W1, &b1, 1, 2, 4);
        auto h_pre = layer1.forward();

        ops::swish<T, S, A> act1(h_pre);
        auto h = act1.forward();

        ops::linear<T, S, A> layer2(h, W2, &b2, 1, 4, 1);
        auto out_pre = layer2.forward();

        float out = 1.0f / (1.0f + std::exp(-out_pre[0]));

        std::printf("  [%.0f, %.0f] -> %.4f (target: %.0f)\n",
                    X_data[sample * 2], X_data[sample * 2 + 1],
                    out, Y_data[sample]);
    }

    return 0;
}
