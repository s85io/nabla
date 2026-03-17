#include <nabla/gpu.hpp>
#include <cassert>
#include <cmath>
#include <cstdio>

using namespace nabla;

constexpr float EPS = 1e-5f;

bool approx(float a, float b, float tol = EPS) {
    return std::fabs(a - b) < tol;
}

void test_gpu_multiply() {
    tensor a(dynamic_shape{{4}}, {1.0f, 2.0f, 3.0f, 4.0f});
    tensor b(dynamic_shape{{4}}, {5.0f, 6.0f, 7.0f, 8.0f});

    auto c = multiply(execution::gpu, a, b);

    assert(approx(c[0], 5.0f));
    assert(approx(c[1], 12.0f));
    assert(approx(c[2], 21.0f));
    assert(approx(c[3], 32.0f));
}

void test_gpu_multiply_matches_cpu() {
    tensor a(dynamic_shape{{8}}, {1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f, 7.0f, 8.0f});
    tensor b(dynamic_shape{{8}}, {0.5f, 1.5f, 2.5f, 3.5f, 4.5f, 5.5f, 6.5f, 7.5f});

    auto c_cpu = multiply(execution::seq, a, b);
    auto c_gpu = multiply(execution::gpu, a, b);

    for (size_t i = 0; i < 8; ++i) {
        assert(approx(c_cpu[i], c_gpu[i]));
    }
}

void test_copy_host_device() {
    tensor host_t(dynamic_shape{{4}}, {1.0f, 2.0f, 3.0f, 4.0f});
    auto dev_t = to_device(host_t);
    auto back = to_host(dev_t);

    for (size_t i = 0; i < 4; ++i) {
        assert(approx(back[i], host_t[i]));
    }
}

void test_backend() {
    auto& be = backend::get_backend();
    assert(be.name() == "cpu_fallback");
    assert(be.device_count() == 0);

    void* ptr = be.malloc(128);
    assert(ptr != nullptr);
    be.free(ptr);
}

int main() {
    test_gpu_multiply();
    test_gpu_multiply_matches_cpu();
    test_copy_host_device();
    test_backend();

    std::printf("test_gpu: all tests passed\n");
    return 0;
}
