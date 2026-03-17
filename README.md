# ∇ Nabla

**Autodiff and tensor computing for modern C++.**

Nabla is a header-only C++23 library for building and training neural networks. It follows the conventions of the C++ standard library: concepts over inheritance, value semantics, allocator-aware containers, execution policies, and zero-cost abstractions.

No frameworks. No runtime. No Python. Just C++.

---

## Quick start

```bash
cmake -B build
cmake --build build -j$(nproc)
ctest --test-dir build --output-on-failure
```

```cpp
#include <nabla/tensor.hpp>
#include <nabla/ops.hpp>

using namespace nabla;

int main() {
    tensor x(dynamic_shape{{32, 768}});
    tensor W(dynamic_shape{{768, 768}});
    W.set_requires_grad(true);

    // Matmul
    ops::matmul<float, dynamic_shape, std::allocator<float>> mm(x, W, 32, 768, 768);
    auto y = mm.forward();

    // Softmax
    ops::softmax<float, dynamic_shape, std::allocator<float>> sm(y, 32, 768);
    auto probs = sm.forward();
}
```

---

## Architecture

```
include/nabla/
├── tensor.hpp    Core tensor type, autodiff tape, execution policies, SIMD
├── ops.hpp       All differentiable operations (forward + backward)
├── gpu.hpp       Device memory, Flash Attention, backend abstraction
└── nabla.hpp     Convenience header (includes all of the above)
```

### Headers

| Header | Contents |
|--------|----------|
| `<nabla/tensor.hpp>` | `basic_tensor`, `dynamic_shape`, `static_shape`, type-erasure tape, `differentiable_op` concept, SIMD kernels, execution policies (`seq`, `simd`) |
| `<nabla/ops.hpp>` | `matmul`, `linear`, `softmax`, `rms_norm`, `swish`, `swiglu_ffn`, `rope`, `embedding`, `add`, `cross_entropy_loss`, `multi_head_attention`, `adamw_optimizer` |
| `<nabla/gpu.hpp>` | `device_allocator`, `device_tensor`, memory tags, `flash_attention`, GPU backend concept, CPU fallback |

---

## Core types

### `basic_tensor<Scalar, Shape, Allocator>`

The central type. Modeled after `std::basic_string` — parameterised on scalar type, shape representation, and allocator.

```cpp
using tensor   = basic_tensor<float, dynamic_shape>;                   // default
using tensor_d = basic_tensor<double, dynamic_shape>;                  // double
using device_tensor<T> = basic_tensor<T, dynamic_shape, device_allocator<T>>;  // GPU
```

A tensor carries data, shape, gradient, and a creator pointer (the tape).

### `differentiable_op<Op, T>`

The single concept every operation must satisfy:

```cpp
template <typename Op, typename T>
concept differentiable_op = requires(Op op, const T& grad_output) {
    { op.forward() }             -> convertible_to<T>;
    { op.backward(grad_output) } -> same_as<void>;
    { op.operands() }            -> ranges::range;
};
```

### Execution policies

```cpp
auto y = nabla::multiply(execution::seq,  a, b);  // scalar loop
auto y = nabla::multiply(execution::simd, a, b);  // SIMD (if available)
auto y = nabla::multiply(execution::gpu,  a, b);  // GPU (CPU fallback)
```

---

## Operations

Every operation has `forward()` and `backward()`:

| Operation | Forward | Backward |
|-----------|---------|----------|
| `add` | a + b | pass-through |
| `elementwise_mul` | a ⊙ b | ∂L/∂a = grad ⊙ b |
| `matmul` | A @ B | ∂L/∂A = grad @ Bᵀ |
| `linear` | x @ Wᵀ + b | full chain rule |
| `softmax` | exp(xᵢ) / Σexp(xⱼ) | Jacobian-vector product |
| `rms_norm` | (x / rms) · γ | chain rule with rms |
| `swish` | x · σ(x) | σ + x·σ·(1−σ) |
| `rope` | 2D rotation by θ(pos) | inverse rotation |
| `embedding` | table[idx] | scatter add |
| `cross_entropy` | −log P[target] | P − one_hot |
| `multi_head_attention` | full MHA | full backward |

---

## Examples

### XOR network

A complete autodiff training loop solving XOR:

```bash
./build/examples/xor_network
```

### GPU compute (CPU fallback)

```bash
./build/examples/gpu_compute
```

---

## Requirements

- C++23 compiler (GCC 13+, Clang 17+)
- CMake 3.25+
- Optional: `<experimental/simd>` for SIMD kernels (GCC 11+)
- Optional: CUDA/ROCm/SYCL/Metal for GPU (currently CPU fallback only)

---

## Planned

- `transformer_block` — full transformer layer composition
- Real GPU backends (CUDA, HIP, SYCL, Metal)
- SIMD benchmark example
- Mixed precision (bfloat16)

---

## License

MIT
