// ============================================================================
// nabla/tensor.hpp — Core tensor type, autodiff tape, execution policies
// ============================================================================

#pragma once

#include <cstddef>
#include <memory>
#include <span>
#include <array>
#include <ranges>
#include <concepts>
#include <functional>
#include <algorithm>
#include <numeric>
#include <cmath>
#include <cstring>
#include <type_traits>
#include <cassert>
#include <vector>
#include <queue>
#include <stack>
#include <unordered_map>
#include <unordered_set>
#include <initializer_list>

// SIMD support detection
#if __has_include(<experimental/simd>)
    #include <experimental/simd>
    #define NABLA_HAS_SIMD 1
#else
    #define NABLA_HAS_SIMD 0
#endif

namespace nabla {

// ============================================================================
// 1. CONCEPTS
// ============================================================================

template <typename S>
concept tensor_storage = requires(S s, size_t i) {
    typename S::value_type;
    typename S::size_type;
    { s.data() }        -> std::contiguous_iterator;
    { s.size() }        -> std::convertible_to<size_t>;
    { s[i] }            -> std::convertible_to<typename S::value_type>;
};

template <typename Op, typename T>
concept differentiable_op = requires(Op op, const T& grad_output) {
    { op.forward() }               -> std::convertible_to<T>;
    { op.backward(grad_output) }   -> std::same_as<void>;
    { op.operands() }              -> std::ranges::range;
};

template <typename T>
concept scalar = std::floating_point<T> || requires {
    requires sizeof(T) >= 2;
    requires std::is_trivially_copyable_v<T>;
};

// Execution policy concept — general, does not require simd_tag
template <typename P>
concept execution_policy = requires {
    typename P::policy_tag;
};

// ============================================================================
// 2. EXECUTION POLICIES
// ============================================================================

namespace execution {

    struct seq_tag {};
    struct simd_tag {};

    struct sequenced_policy {
        using policy_tag = seq_tag;
    };

#if NABLA_HAS_SIMD
    struct simd_policy {
        using policy_tag = simd_tag;
    };
#endif

    inline constexpr sequenced_policy seq{};
#if NABLA_HAS_SIMD
    inline constexpr simd_policy      simd{};
#endif

} // namespace execution


// ============================================================================
// 3. SHAPE
// ============================================================================

inline constexpr size_t dynamic_extent_v = static_cast<size_t>(-1);

template <size_t... Dims>
struct static_shape {
    static constexpr size_t rank = sizeof...(Dims);
    static constexpr std::array<size_t, rank> dims = {Dims...};
    static constexpr size_t total_size = (Dims * ...);

    constexpr size_t operator[](size_t i) const { return dims[i]; }
    constexpr size_t size() const { return total_size; }
};

struct dynamic_shape {
    std::vector<size_t> dims;

    size_t rank() const { return dims.size(); }
    size_t operator[](size_t i) const { return dims[i]; }
    size_t size() const {
        return std::accumulate(dims.begin(), dims.end(),
                               size_t{1}, std::multiplies<>{});
    }
};


// ============================================================================
// 4. BASIC_TENSOR
// ============================================================================

struct tape_node_base {
    virtual ~tape_node_base() = default;
    virtual void propagate(const void* grad_output) = 0;

    // For topological backward: collect input edges (operand creators)
    struct input_edge {
        tape_node_base* creator;
        void*           grad_data;
    };
    virtual void get_input_edges(std::vector<input_edge>& out) const = 0;
    virtual void ensure_operand_grads() const = 0;
};

template <typename Op, typename T>
    requires differentiable_op<Op, T>
struct tape_node final : tape_node_base {
    Op op;
    explicit tape_node(Op&& o) : op(std::move(o)) {}

    void propagate(const void* grad_output) override {
        // grad_output is a Scalar* pointing to the gradient data.
        // Wrap it in a tensor with the same shape as op.result for backward().
        T grad_tensor(op.result.shape());
        auto* src = static_cast<const typename T::value_type*>(grad_output);
        std::copy_n(src, grad_tensor.total_size(), grad_tensor.data());
        op.backward(grad_tensor);
    }

    void get_input_edges(std::vector<input_edge>& out) const override {
        for (auto* t : op.operands()) {
            if (t && t->creator())
                out.push_back({t->creator(), t->grad_data()});
        }
    }

    void ensure_operand_grads() const override {
        for (auto* t : op.operands()) {
            if (t && t->requires_grad() && t->grad().empty())
                t->set_requires_grad(true);
        }
    }
};


template <
    scalar    Scalar    = float,
    typename  Shape     = dynamic_shape,
    typename  Allocator = std::allocator<Scalar>
>
class basic_tensor {
public:
    using value_type      = Scalar;
    using allocator_type  = Allocator;
    using size_type       = size_t;
    using difference_type = ptrdiff_t;
    using reference       = Scalar&;
    using const_reference = const Scalar&;
    using pointer         = Scalar*;
    using const_pointer   = const Scalar*;
    using shape_type      = Shape;

    using iterator        = pointer;
    using const_iterator  = const_pointer;

    iterator       begin()        { return data_.data(); }
    iterator       end()          { return data_.data() + total_size(); }
    const_iterator begin()  const { return data_.data(); }
    const_iterator end()    const { return data_.data() + total_size(); }
    const_iterator cbegin() const { return begin(); }
    const_iterator cend()   const { return end(); }

private:
    std::vector<Scalar, Allocator> data_;
    Shape                          shape_;

    // Autograd
    std::vector<Scalar, Allocator>  grad_;
    bool                            requires_grad_ = false;
    std::shared_ptr<tape_node_base> creator_;

public:
    // --- Constructors ---

    basic_tensor() = default;

    explicit basic_tensor(Shape shape, const Allocator& alloc = Allocator())
        : data_(shape.size(), Scalar{0}, alloc)
        , shape_(std::move(shape))
        , grad_()
        , requires_grad_(false)
    {}

    basic_tensor(Shape shape, std::initializer_list<Scalar> init,
                 const Allocator& alloc = Allocator())
        : data_(init, alloc)
        , shape_(std::move(shape))
    {
        assert(data_.size() == shape_.size());
    }

    template <std::ranges::input_range R>
        requires std::convertible_to<std::ranges::range_value_t<R>, Scalar>
    basic_tensor(Shape shape, std::from_range_t, R&& r,
                 const Allocator& alloc = Allocator())
        : data_(std::ranges::begin(r), std::ranges::end(r), alloc)
        , shape_(std::move(shape))
    {}

    // --- Data access ---
    pointer       data()        { return data_.data(); }
    const_pointer data()  const { return data_.data(); }
    size_type     total_size()  const { return data_.size(); }
    const Shape&  shape() const { return shape_; }

    reference       operator[](size_type i)       { return data_[i]; }
    const_reference operator[](size_type i) const { return data_[i]; }

    template <typename... Indices>
        requires (sizeof...(Indices) > 1)
    reference operator()(Indices... idx) {
        auto flat = linearize(shape_, idx...);
        return data_[flat];
    }

    template <typename... Indices>
        requires (sizeof...(Indices) > 1)
    const_reference operator()(Indices... idx) const {
        auto flat = linearize(shape_, idx...);
        return data_[flat];
    }

    std::span<Scalar>       as_span()       { return {data_.data(), data_.size()}; }
    std::span<const Scalar> as_span() const { return {data_.data(), data_.size()}; }

    // --- Autograd ---
    bool  requires_grad() const { return requires_grad_; }
    void  set_requires_grad(bool v) {
        requires_grad_ = v;
        if (v && grad_.empty()) {
            grad_.resize(data_.size(), Scalar{0});
        }
    }

    pointer       grad_data()       { return grad_.data(); }
    const_pointer grad_data() const { return grad_.data(); }
    std::span<Scalar>       grad()       { return {grad_.data(), grad_.size()}; }
    std::span<const Scalar> grad() const { return {grad_.data(), grad_.size()}; }

    void set_creator(std::shared_ptr<tape_node_base> node) {
        creator_ = std::move(node);
    }
    tape_node_base* creator() const { return creator_.get(); }

    void zero_grad() {
        std::ranges::fill(grad_, Scalar{0});
    }

    // Backward — full topological sort
    void backward();

private:
    template <typename... Idx>
    static size_t linearize(const Shape& shape, Idx... indices) {
        std::array<size_t, sizeof...(Idx)> idx{static_cast<size_t>(indices)...};
        size_t flat = 0;
        size_t stride = 1;
        for (int i = static_cast<int>(idx.size()) - 1; i >= 0; --i) {
            flat += idx[i] * stride;
            stride *= shape[i];
        }
        return flat;
    }
};

// --- Standard aliases ---

using tensor   = basic_tensor<float,  dynamic_shape>;
using tensor_d = basic_tensor<double, dynamic_shape>;

template <size_t... Dims>
using fixed_tensor = basic_tensor<float, static_shape<Dims...>>;


// ============================================================================
// 5. OPS — basic operations in tensor.hpp
// ============================================================================

namespace ops {

    template <scalar T, typename Shape, typename Alloc>
    struct elementwise_mul {
        using tensor_type = basic_tensor<T, Shape, Alloc>;

        tensor_type* a;
        tensor_type* b;
        tensor_type  result;

        elementwise_mul(tensor_type& a_, tensor_type& b_)
            : a(&a_), b(&b_), result(a_.shape())
        {}

        tensor_type forward() {
            auto sa = a->as_span();
            auto sb = b->as_span();
            auto sr = result.as_span();
            for (size_t i = 0; i < sa.size(); ++i)
                sr[i] = sa[i] * sb[i];
            return result;
        }

        void backward(const tensor_type& grad_output) {
            auto go = grad_output.as_span();
            for (size_t i = 0; i < go.size(); ++i) {
                if (a->requires_grad())
                    a->grad_data()[i] += go[i] * (*b)[i];
                if (b->requires_grad())
                    b->grad_data()[i] += go[i] * (*a)[i];
            }
        }

        auto operands() const {
            return std::array<tensor_type*, 2>{a, b};
        }
    };

    template <scalar T, typename Shape, typename Alloc>
    struct swish {
        using tensor_type = basic_tensor<T, Shape, Alloc>;

        tensor_type* input;
        tensor_type  sigmoid_cache;
        tensor_type  result;

        explicit swish(tensor_type& x)
            : input(&x)
            , sigmoid_cache(x.shape())
            , result(x.shape())
        {}

        tensor_type forward() {
            auto sx = input->as_span();
            auto sc = sigmoid_cache.as_span();
            auto sr = result.as_span();
            for (size_t i = 0; i < sx.size(); ++i) {
                sc[i] = T{1} / (T{1} + std::exp(-sx[i]));
                sr[i] = sx[i] * sc[i];
            }
            return result;
        }

        void backward(const tensor_type& grad_output) {
            if (!input->requires_grad()) return;
            auto go = grad_output.as_span();
            auto sx = input->as_span();
            auto sc = sigmoid_cache.as_span();
            for (size_t i = 0; i < go.size(); ++i) {
                T grad_swish = sc[i] + sx[i] * sc[i] * (T{1} - sc[i]);
                input->grad_data()[i] += go[i] * grad_swish;
            }
        }

        auto operands() const {
            return std::array<tensor_type*, 1>{input};
        }
    };

} // namespace ops


// ============================================================================
// 6. FREE FUNCTIONS — operators and algorithms
// ============================================================================

template <scalar T, typename S, typename A>
basic_tensor<T, S, A> operator*(basic_tensor<T, S, A>& a,
                                 basic_tensor<T, S, A>& b) {
    using tensor_t = basic_tensor<T, S, A>;
    using op_t = ops::elementwise_mul<T, S, A>;

    auto op = op_t(a, b);
    auto result = op.forward();

    if (a.requires_grad() || b.requires_grad()) {
        result.set_requires_grad(true);
        result.set_creator(
            std::make_shared<tape_node<op_t, tensor_t>>(std::move(op))
        );
    }

    return result;
}

namespace views {

    template <scalar T, typename S, typename A>
    auto chunk(basic_tensor<T, S, A>& t, size_t chunk_size) {
        return t.as_span() | std::views::chunk(chunk_size);
    }

    template <scalar T, typename S, typename A>
    auto slide(basic_tensor<T, S, A>& t, size_t window_size) {
        return t.as_span() | std::views::slide(window_size);
    }

} // namespace views


// ============================================================================
// 7. SIMD KERNELS
// ============================================================================

namespace detail {

    // Scalar implementation (seq policy)
    template <scalar T>
    void mul_kernel(execution::sequenced_policy,
                    const T* a, const T* b, T* out, size_t n) {
        for (size_t i = 0; i < n; ++i)
            out[i] = a[i] * b[i];
    }

#if NABLA_HAS_SIMD
    namespace stdx = std::experimental;

    template <scalar T>
        requires (requires { typename stdx::native_simd<T>; })
    void mul_kernel(execution::simd_policy,
                    const T* a, const T* b, T* out, size_t n) {
        using simd_t = stdx::native_simd<T>;
        constexpr size_t lanes = simd_t::size();

        size_t i = 0;
        for (; i + lanes <= n; i += lanes) {
            simd_t va(a + i, stdx::element_aligned);
            simd_t vb(b + i, stdx::element_aligned);
            (va * vb).copy_to(out + i, stdx::element_aligned);
        }
        for (; i < n; ++i)
            out[i] = a[i] * b[i];
    }

    template <scalar T>
        requires (requires { typename stdx::native_simd<T>; })
    void sigmoid_kernel(execution::simd_policy,
                        const T* x, T* out, size_t n) {
        using simd_t = stdx::native_simd<T>;
        constexpr size_t lanes = simd_t::size();
        simd_t one(T{1});

        size_t i = 0;
        for (; i + lanes <= n; i += lanes) {
            simd_t vx(x + i, stdx::element_aligned);
            simd_t result = one / (one + exp(-vx));
            result.copy_to(out + i, stdx::element_aligned);
        }
        for (; i < n; ++i)
            out[i] = T{1} / (T{1} + std::exp(-x[i]));
    }
#endif // NABLA_HAS_SIMD

} // namespace detail


// --- Public API: kernel dispatch via policy ---

template <typename ExecPolicy, scalar T, typename S, typename A>
    requires execution_policy<ExecPolicy>
basic_tensor<T, S, A> multiply(ExecPolicy policy,
                                basic_tensor<T, S, A>& a,
                                basic_tensor<T, S, A>& b) {
    basic_tensor<T, S, A> result(a.shape());
    detail::mul_kernel(policy, a.data(), b.data(),
                       result.data(), a.total_size());
    return result;
}


// ============================================================================
// 8. RMS_NORM — as free function
// ============================================================================

template <typename ExecPolicy, scalar T, typename S, typename A>
basic_tensor<T, S, A> rms_norm(ExecPolicy /*policy*/,
                                basic_tensor<T, S, A>& input,
                                basic_tensor<T, S, A>& gamma,
                                T epsilon = T{1e-6}) {
    auto x = input.as_span();
    size_t n = x.size();

    T sum_sq = std::transform_reduce(
        x.begin(), x.end(), T{0},
        std::plus<>{},
        [](T val) { return val * val; }
    );
    T rms = std::sqrt(sum_sq / static_cast<T>(n) + epsilon);

    basic_tensor<T, S, A> result(input.shape());
    auto g = gamma.as_span();
    auto r = result.as_span();
    for (size_t i = 0; i < n; ++i) {
        r[i] = (x[i] / rms) * g[i];
    }

    return result;
}


// ============================================================================
// 9. BACKWARD — topological sort (Kahn's algorithm)
// ============================================================================

template <scalar T, typename S, typename A>
void basic_tensor<T, S, A>::backward() {
    assert(total_size() == 1 && "backward() only on scalar loss");
    assert(requires_grad_);

    // Seed gradient = 1.0
    grad_.assign(total_size(), T{1});

    if (!creator_) return;

    // Maps: node -> output tensor's grad pointer, node -> in-degree
    std::unordered_map<tape_node_base*, void*>  output_grad;
    std::unordered_map<tape_node_base*, size_t> in_degree;

    output_grad[creator_.get()] = grad_.data();
    in_degree[creator_.get()] = 0;

    // BFS discovery: find all reachable nodes, map each to its output grad
    {
        std::queue<tape_node_base*> discover;
        discover.push(creator_.get());

        while (!discover.empty()) {
            auto* node = discover.front();
            discover.pop();

            node->ensure_operand_grads();

            std::vector<tape_node_base::input_edge> edges;
            node->get_input_edges(edges);

            for (auto& edge : edges) {
                if (!output_grad.contains(edge.creator)) {
                    output_grad[edge.creator] = edge.grad_data;
                    in_degree[edge.creator] = 0;
                    discover.push(edge.creator);
                }
            }
        }
    }

    // Count in-degrees: how many consumers must propagate before this node
    for (auto& [node, deg] : in_degree) {
        std::vector<tape_node_base::input_edge> edges;
        node->get_input_edges(edges);
        for (auto& edge : edges) {
            if (in_degree.contains(edge.creator))
                in_degree[edge.creator]++;
        }
    }

    // Kahn's BFS: process nodes in topological order
    std::queue<tape_node_base*> ready;
    for (auto& [node, deg] : in_degree) {
        if (deg == 0)
            ready.push(node);
    }

    while (!ready.empty()) {
        auto* node = ready.front();
        ready.pop();

        node->propagate(output_grad[node]);

        std::vector<tape_node_base::input_edge> edges;
        node->get_input_edges(edges);
        for (auto& edge : edges) {
            if (in_degree.contains(edge.creator)) {
                if (--in_degree[edge.creator] == 0)
                    ready.push(edge.creator);
            }
        }
    }
}


// ============================================================================
// 10. LITERALS
// ============================================================================

namespace literals {
    constexpr size_t operator""_dim(unsigned long long n) {
        return static_cast<size_t>(n);
    }
}

} // namespace nabla
