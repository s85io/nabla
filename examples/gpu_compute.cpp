#include <nabla/gpu.hpp>
#include <cstdio>
#include <cmath>

using namespace nabla;

int main() {
    std::printf("=== GPU Compute (CPU Fallback) ===\n\n");

    // Backend info
    auto& be = backend::get_backend();
    std::printf("Backend: %.*s\n", static_cast<int>(be.name().size()), be.name().data());
    std::printf("Device count: %d\n\n", be.device_count());

    // GPU multiply
    tensor a(dynamic_shape{{8}}, {1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f, 7.0f, 8.0f});
    tensor b(dynamic_shape{{8}}, {0.1f, 0.2f, 0.3f, 0.4f, 0.5f, 0.6f, 0.7f, 0.8f});

    auto c_seq = multiply(execution::seq, a, b);
    auto c_gpu = multiply(execution::gpu, a, b);

    std::printf("a * b (sequential): ");
    for (size_t i = 0; i < 8; ++i) std::printf("%.2f ", c_seq[i]);
    std::printf("\n");

    std::printf("a * b (GPU):        ");
    for (size_t i = 0; i < 8; ++i) std::printf("%.2f ", c_gpu[i]);
    std::printf("\n\n");

    // Verify match
    bool match = true;
    for (size_t i = 0; i < 8; ++i) {
        if (std::fabs(c_seq[i] - c_gpu[i]) > 1e-6f) {
            match = false;
            break;
        }
    }
    std::printf("Results match: %s\n", match ? "yes" : "NO");

    // Host <-> Device transfer
    auto dev = to_device(a);
    auto host = to_host(dev);

    std::printf("\nRoundtrip host->device->host: ");
    bool rt_ok = true;
    for (size_t i = 0; i < 8; ++i) {
        if (std::fabs(a[i] - host[i]) > 1e-6f) rt_ok = false;
    }
    std::printf("%s\n", rt_ok ? "OK" : "FAILED");

    return 0;
}
