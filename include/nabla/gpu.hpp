// ============================================================================
// nabla/gpu.hpp — GPU backend & Flash Attention
// ============================================================================

#pragma once

#include "tensor.hpp"

#include <cstddef>
#include <memory>
#include <span>
#include <array>
#include <concepts>
#include <type_traits>
#include <cmath>
#include <cstring>
#include <limits>
#include <cassert>
#include <vector>
#include <optional>
#include <functional>

// GPU stubs for CPU fallback
#ifndef GPU_DEVICE
#define GPU_DEVICE
#endif

#ifndef GPU_SHARED
#define GPU_SHARED
#endif

namespace nabla {

// ============================================================================
// PART 1: MEMORY MODEL
// ============================================================================

namespace memory {

    struct host_memory_tag {};
    struct device_memory_tag {};
    struct shared_memory_tag {};
    struct managed_memory_tag {};

    inline constexpr host_memory_tag    host{};
    inline constexpr device_memory_tag  device{};
    inline constexpr shared_memory_tag  shared{};
    inline constexpr managed_memory_tag managed{};

} // namespace memory


// Allocator memory tag trait — default is host
template <class A>
struct allocator_memory_tag {
    using type = memory::host_memory_tag;
};

template <typename R>
concept device_memory_resource = requires(R r, size_t bytes, size_t align) {
    { r.allocate(bytes, align) }                    -> std::same_as<void*>;
    { r.deallocate(static_cast<void*>(nullptr),
                   bytes, align) }                  -> std::same_as<void>;
    { r.memory_kind() }                             -> std::same_as<int>;
};


// ============================================================================
// GPU ALLOCATOR
// ============================================================================

template <typename T, typename MemoryTag = memory::device_memory_tag>
class device_allocator {
public:
    using value_type = T;
    using memory_tag = MemoryTag;

    [[nodiscard]] T* allocate(size_t n) {
        // CPU fallback: use standard allocation
        return static_cast<T*>(::operator new(n * sizeof(T)));
    }

    void deallocate(T* ptr, size_t /*n*/) {
        ::operator delete(ptr);
    }

    bool operator==(const device_allocator&) const = default;
};

// Specialize memory tag for device_allocator
template <typename T, typename MemoryTag>
struct allocator_memory_tag<device_allocator<T, MemoryTag>> {
    using type = MemoryTag;
};


// --- GPU tensor aliases ---

template <typename T = float>
using device_tensor = basic_tensor<T, dynamic_shape,
                                    device_allocator<T, memory::device_memory_tag>>;

template <typename T = float>
using managed_tensor = basic_tensor<T, dynamic_shape,
                                     device_allocator<T, memory::managed_memory_tag>>;

template <typename T, size_t... Dims>
using sram_tensor = basic_tensor<T, static_shape<Dims...>,
                                  device_allocator<T, memory::shared_memory_tag>>;


// ============================================================================
// PART 2: GPU EXECUTION POLICY
// ============================================================================

namespace execution {

    struct gpu_tag {};

    struct gpu_launch_config {
        std::array<size_t, 3> grid_dim   = {1, 1, 1};
        std::array<size_t, 3> block_dim  = {256, 1, 1};
        size_t shared_memory_bytes  = 0;
        int    stream_id            = 0;
    };

    struct gpu_policy {
        using policy_tag = gpu_tag;

        gpu_launch_config config;

        constexpr gpu_policy() = default;
        constexpr explicit gpu_policy(gpu_launch_config cfg) : config(cfg) {}
    };

    inline constexpr gpu_policy gpu{};

    constexpr gpu_policy gpu_with(size_t blocks, size_t threads,
                                   size_t shared_mem = 0) {
        return gpu_policy{{
            .grid_dim  = {blocks, 1, 1},
            .block_dim = {threads, 1, 1},
            .shared_memory_bytes = shared_mem
        }};
    }

} // namespace execution


// ============================================================================
// PART 3: DATA TRANSFER
// ============================================================================

enum class memcpy_kind {
    host_to_device,
    device_to_host,
    same
};

// GPU memcpy stub — CPU fallback
inline void gpu_memcpy(void* dst, const void* src, size_t bytes, memcpy_kind /*kind*/) {
    std::memcpy(dst, src, bytes);
}

// GPU launch stub — CPU fallback
template <typename F>
void gpu_launch(execution::gpu_launch_config cfg, F&& kernel) {
    size_t total_threads = cfg.grid_dim[0] * cfg.block_dim[0];
    for (size_t i = 0; i < total_threads; ++i) {
        kernel(i / cfg.block_dim[0], i % cfg.block_dim[0]);
    }
}

inline void gpu_sync_threads() {} // no-op on CPU

template <typename Src, typename Dst>
concept transferable = requires {
    typename Src::allocator_type;
    typename Dst::allocator_type;
};

template <typename T, typename ShapeA, typename AllocA,
          typename ShapeB, typename AllocB>
void copy(const basic_tensor<T, ShapeA, AllocA>& src,
               basic_tensor<T, ShapeB, AllocB>& dst) {
    assert(src.total_size() == dst.total_size());

    using src_mem = typename allocator_memory_tag<AllocA>::type;
    using dst_mem = typename allocator_memory_tag<AllocB>::type;

    if constexpr (std::is_same_v<src_mem, memory::host_memory_tag> &&
                  std::is_same_v<dst_mem, memory::device_memory_tag>) {
        gpu_memcpy(dst.data(), src.data(),
                   src.total_size() * sizeof(T),
                   memcpy_kind::host_to_device);
    }
    else if constexpr (std::is_same_v<src_mem, memory::device_memory_tag> &&
                       std::is_same_v<dst_mem, memory::host_memory_tag>) {
        gpu_memcpy(dst.data(), src.data(),
                   src.total_size() * sizeof(T),
                   memcpy_kind::device_to_host);
    }
    else {
        gpu_memcpy(dst.data(), src.data(),
                   src.total_size() * sizeof(T),
                   memcpy_kind::same);
    }

    if (src.requires_grad() && dst.requires_grad()) {
        gpu_memcpy(dst.grad_data(), src.grad_data(),
                   src.total_size() * sizeof(T),
                   memcpy_kind::same);
    }
}

template <typename T, typename Shape, typename Alloc>
device_tensor<T> to_device(const basic_tensor<T, Shape, Alloc>& host_tensor) {
    device_tensor<T> result(host_tensor.shape());
    copy(host_tensor, result);
    return result;
}

template <typename T, typename Shape, typename Alloc>
tensor to_host(const basic_tensor<T, Shape, Alloc>& dev_tensor) {
    tensor result(dev_tensor.shape());
    copy(dev_tensor, result);
    return result;
}


// ============================================================================
// PART 4: GPU KERNELS
// ============================================================================

namespace detail {

    template <scalar T>
    void mul_kernel(execution::gpu_policy policy,
                    const T* a, const T* b, T* out, size_t n) {
        gpu_launch(policy.config, [=] GPU_DEVICE (size_t block_id, size_t tid) {
            size_t thread_id = block_id * policy.config.block_dim[0] + tid;
            if (thread_id < n) {
                out[thread_id] = a[thread_id] * b[thread_id];
            }
        });
    }

    template <scalar T>
    void rms_norm_kernel(execution::gpu_policy policy,
                         const T* input, const T* gamma, T* output,
                         size_t hidden_size, T epsilon) {
        // CPU fallback: simple sequential implementation
        T sum_sq = T{0};
        for (size_t i = 0; i < hidden_size; ++i)
            sum_sq += input[i] * input[i];

        T rms = std::sqrt(sum_sq / static_cast<T>(hidden_size) + epsilon);

        for (size_t i = 0; i < hidden_size; ++i)
            output[i] = (input[i] / rms) * gamma[i];
    }

} // namespace detail


// Public API: GPU multiply
template <scalar T, typename S, typename A>
basic_tensor<T, S, A> multiply(execution::gpu_policy policy,
                                basic_tensor<T, S, A>& a,
                                basic_tensor<T, S, A>& b) {
    basic_tensor<T, S, A> result(a.shape());
    detail::mul_kernel(policy, a.data(), b.data(),
                       result.data(), a.total_size());
    return result;
}


// ============================================================================
// PART 5: FLASH ATTENTION
// ============================================================================

namespace attention {

    struct flash_config {
        size_t block_row;
        size_t block_col;
        size_t head_dim;
        bool   is_causal;
        float  softmax_scale;
    };

    constexpr flash_config auto_config(size_t head_dim,
                                        size_t sram_bytes = 49152,
                                        bool causal = false) {
        size_t block_size = 64;
        while ((block_size * block_size +
                block_size * head_dim * 3) * sizeof(float) > sram_bytes) {
            block_size /= 2;
        }

        return flash_config{
            .block_row     = block_size,
            .block_col     = block_size,
            .head_dim      = head_dim,
            .is_causal     = causal,
            .softmax_scale = 1.0f / std::sqrt(static_cast<float>(head_dim))
        };
    }

    // CPU fallback implementation of flash attention
    template <scalar T>
    struct flash_attention_op {
        using tensor_type = basic_tensor<T, dynamic_shape>;

        tensor_type* Q;
        tensor_type* K;
        tensor_type* V;
        tensor_type  O;
        tensor_type  L;

        flash_config cfg;

        flash_attention_op(tensor_type& q, tensor_type& k, tensor_type& v,
                           flash_config config)
            : Q(&q), K(&k), V(&v)
            , O(q.shape())
            , L(dynamic_shape{{q.total_size() / config.head_dim}})
            , cfg(config)
        {}

        tensor_type forward() {
            const size_t N = Q->total_size() / cfg.head_dim;
            const size_t d = cfg.head_dim;
            const size_t Br = cfg.block_row;
            const size_t Bc = cfg.block_col;
            const T scale = static_cast<T>(cfg.softmax_scale);

            const T* Q_data = Q->data();
            const T* K_data = K->data();
            const T* V_data = V->data();
            T*       O_data = O.data();
            T*       L_data = L.data();

            // Process each row
            for (size_t row = 0; row < N; ++row) {
                std::vector<T> O_acc(d, T{0});
                T m_i = -std::numeric_limits<T>::infinity();
                T l_i = T{0};

                size_t num_kv_blocks = (N + Bc - 1) / Bc;
                for (size_t kv_block = 0; kv_block < num_kv_blocks; ++kv_block) {
                    if (cfg.is_causal && kv_block * Bc > row) break;

                    size_t kv_start = kv_block * Bc;
                    T row_max = -std::numeric_limits<T>::infinity();

                    // Compute attention scores for this block
                    std::vector<T> S_block(Bc, T{0});
                    for (size_t j = 0; j < Bc && (kv_start + j) < N; ++j) {
                        T dot = T{0};
                        for (size_t k = 0; k < d; ++k) {
                            dot += Q_data[row * d + k] * K_data[(kv_start + j) * d + k];
                        }
                        dot *= scale;

                        if (cfg.is_causal && (kv_start + j) > row) {
                            dot = -std::numeric_limits<T>::infinity();
                        }

                        S_block[j] = dot;
                        row_max = std::max(row_max, dot);
                    }

                    // Online softmax update
                    T m_new = std::max(m_i, row_max);
                    T correction = std::exp(m_i - m_new);

                    T l_new = correction * l_i;
                    for (size_t j = 0; j < Bc && (kv_start + j) < N; ++j) {
                        T p = std::exp(S_block[j] - m_new);
                        S_block[j] = p;
                        l_new += p;
                    }

                    // Update accumulator
                    T scale_old = (l_i > T{0}) ? correction * l_i / l_new : T{0};
                    T scale_new = T{1} / l_new;

                    for (size_t k = 0; k < d; ++k) {
                        O_acc[k] *= scale_old;
                        for (size_t j = 0; j < Bc && (kv_start + j) < N; ++j) {
                            O_acc[k] += scale_new * S_block[j] * V_data[(kv_start + j) * d + k];
                        }
                    }

                    m_i = m_new;
                    l_i = l_new;
                }

                for (size_t k = 0; k < d; ++k) {
                    O_data[row * d + k] = O_acc[k];
                }
                L_data[row] = m_i + std::log(l_i);
            }

            return O;
        }

        void backward(const tensor_type& /*grad_output*/) {
            // Flash attention backward — recomputes S from Q, K, L
            // Stub for now
        }

        auto operands() const {
            return std::array<tensor_type*, 3>{Q, K, V};
        }
    };

    template <scalar T>
    basic_tensor<T, dynamic_shape> flash(execution::gpu_policy /*policy*/,
                           basic_tensor<T, dynamic_shape>& Q,
                           basic_tensor<T, dynamic_shape>& K,
                           basic_tensor<T, dynamic_shape>& V,
                           std::optional<flash_config> cfg_opt = std::nullopt) {
        size_t head_dim = Q.shape()[Q.shape().rank() - 1];
        flash_config cfg = cfg_opt.value_or(auto_config(head_dim));

        auto op = flash_attention_op<T>(Q, K, V, cfg);
        auto result = op.forward();

        if (Q.requires_grad() || K.requires_grad() || V.requires_grad()) {
            using op_t = flash_attention_op<T>;
            using tensor_t = basic_tensor<T, dynamic_shape>;
            result.set_requires_grad(true);
            result.set_creator(
                std::make_shared<tape_node<op_t, tensor_t>>(std::move(op))
            );
        }

        return result;
    }

} // namespace attention


// ============================================================================
// PART 6: BACKEND ABSTRACTION
// ============================================================================

namespace backend {

    template <typename B>
    concept gpu_backend = requires(B b) {
        { b.name() }                               -> std::convertible_to<std::string_view>;
        { b.device_count() }                        -> std::convertible_to<int>;
        { b.malloc(size_t{}) }                      -> std::same_as<void*>;
        { b.free(static_cast<void*>(nullptr)) }     -> std::same_as<void>;
        { b.memcpy(nullptr, nullptr, size_t{}, 0) } -> std::same_as<void>;
        { b.synchronize() }                         -> std::same_as<void>;
        { b.launch_kernel(execution::gpu_launch_config{}, [](size_t, size_t){}) };
    };

    struct cpu_fallback_backend {
        std::string_view name() const { return "cpu_fallback"; }
        int device_count() const { return 0; }
        void* malloc(size_t bytes) { return ::operator new(bytes); }
        void free(void* ptr) { ::operator delete(ptr); }
        void memcpy(void* dst, const void* src, size_t bytes, int) {
            std::memcpy(dst, src, bytes);
        }
        void synchronize() {}

        template <typename F>
        void launch_kernel(execution::gpu_launch_config cfg, F&& kernel) {
            size_t total_threads = cfg.grid_dim[0] * cfg.block_dim[0];
            for (size_t i = 0; i < total_threads; ++i) {
                kernel(i / cfg.block_dim[0], i % cfg.block_dim[0]);
            }
        }
    };

    using default_backend = cpu_fallback_backend;

    inline default_backend& get_backend() {
        static default_backend instance;
        return instance;
    }

} // namespace backend


} // namespace nabla
