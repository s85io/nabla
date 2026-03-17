#include <nabla/tensor.hpp>
#include <cassert>
#include <cmath>
#include <cstdio>

using namespace nabla;

void test_dynamic_shape() {
    dynamic_shape s{{3, 4, 5}};
    assert(s.rank() == 3);
    assert(s[0] == 3);
    assert(s[1] == 4);
    assert(s[2] == 5);
    assert(s.size() == 60);
}

void test_tensor_creation() {
    tensor t(dynamic_shape{{2, 3}});
    assert(t.total_size() == 6);
    assert(t.shape()[0] == 2);
    assert(t.shape()[1] == 3);

    // Should be zero-initialized
    for (size_t i = 0; i < t.total_size(); ++i) {
        assert(t[i] == 0.0f);
    }
}

void test_initializer_list() {
    tensor t(dynamic_shape{{3}}, {1.0f, 2.0f, 3.0f});
    assert(t.total_size() == 3);
    assert(t[0] == 1.0f);
    assert(t[1] == 2.0f);
    assert(t[2] == 3.0f);
}

void test_requires_grad() {
    tensor t(dynamic_shape{{4}}, {1.0f, 2.0f, 3.0f, 4.0f});
    assert(!t.requires_grad());

    t.set_requires_grad(true);
    assert(t.requires_grad());

    // Gradient should be allocated and zeroed
    auto g = t.grad();
    assert(g.size() == 4);
    for (size_t i = 0; i < g.size(); ++i) {
        assert(g[i] == 0.0f);
    }
}

void test_zero_grad() {
    tensor t(dynamic_shape{{3}}, {1.0f, 2.0f, 3.0f});
    t.set_requires_grad(true);

    // Manually set gradient
    t.grad_data()[0] = 10.0f;
    t.grad_data()[1] = 20.0f;
    t.grad_data()[2] = 30.0f;

    t.zero_grad();

    for (size_t i = 0; i < 3; ++i) {
        assert(t.grad()[i] == 0.0f);
    }
}

void test_as_span() {
    tensor t(dynamic_shape{{4}}, {1.0f, 2.0f, 3.0f, 4.0f});
    auto s = t.as_span();
    assert(s.size() == 4);
    assert(s[0] == 1.0f);
    assert(s[3] == 4.0f);
}

void test_iterators() {
    tensor t(dynamic_shape{{3}}, {10.0f, 20.0f, 30.0f});
    float sum = 0.0f;
    for (auto val : t) {
        sum += val;
    }
    assert(sum == 60.0f);
}

void test_multidim_access() {
    tensor t(dynamic_shape{{2, 3}}, {1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f});
    assert(t(0, 0) == 1.0f);
    assert(t(0, 2) == 3.0f);
    assert(t(1, 0) == 4.0f);
    assert(t(1, 2) == 6.0f);
}

void test_operator_index() {
    tensor t(dynamic_shape{{4}}, {5.0f, 10.0f, 15.0f, 20.0f});
    assert(t[0] == 5.0f);
    assert(t[3] == 20.0f);

    t[1] = 99.0f;
    assert(t[1] == 99.0f);
}

int main() {
    test_dynamic_shape();
    test_tensor_creation();
    test_initializer_list();
    test_requires_grad();
    test_zero_grad();
    test_as_span();
    test_iterators();
    test_multidim_access();
    test_operator_index();

    std::printf("test_tensor_basic: all tests passed\n");
    return 0;
}
