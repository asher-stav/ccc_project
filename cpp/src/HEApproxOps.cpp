#include "he/HEApproxOps.hpp"

#include <cmath>
#include <stdexcept>

namespace ccc::he {

HEApproxOps::HEApproxOps(std::shared_ptr<HEBackend> backend)
    : backend_(std::move(backend))
{
    if (!backend_) {
        throw std::invalid_argument("backend cannot be null");
    }
}

EncVectorPtr HEApproxOps::polynomial_eval(const EncVectorPtr& x, const std::vector<double>& coeffs)
{
    if (coeffs.empty()) {
        throw std::invalid_argument("polynomial coefficients cannot be empty");
    }

    auto result = constant_like(x, coeffs.back());
    for (auto it = coeffs.rbegin() + 1; it != coeffs.rend(); ++it) {
        result = backend_->mul(result, x);
        result = backend_->add_plain(result, {*it});
    }
    return result;
}

EncVectorPtr HEApproxOps::reciprocal(const EncVectorPtr& x)
{
    // Degree-3 Taylor approximation for 1/x around x=1:
    // y = x - 1, 1 / (1 + y) ~= 1 - y + y^2 - y^3.
    // Expanded in x: 4 - 6x + 4x^2 - x^3.
    return polynomial_eval(x, {4.0, -6.0, 4.0, -1.0});
}

EncVectorPtr HEApproxOps::divide(const EncVectorPtr& numerator, const EncVectorPtr& denominator)
{
    return backend_->mul(numerator, reciprocal(denominator));
}

EncVectorPtr HEApproxOps::log(const EncVectorPtr& x)
{
    // ln(x) Taylor approximation around x=1:
    // y = x - 1, ln(1 + y) ~= y - y^2/2 + y^3/3.
    // Best for x close to 1 and unsafe near 0 unless inputs are normalized.
    auto y = backend_->sub_plain(x, {1.0});
    return polynomial_eval(y, {0.0, 1.0, -0.5, 1.0 / 3.0});
}

EncVectorPtr HEApproxOps::sigmoid(const EncVectorPtr& x)
{
    // Low-degree approximation to sigmoid(x) near [-1, 1].
    return polynomial_eval(x, {0.5, 0.25, 0.0, -1.0 / 48.0});
}

EncVectorPtr HEApproxOps::compare_greater(const EncVectorPtr& a, const EncVectorPtr& b)
{
    auto diff = backend_->sub(a, b);
    return sigmoid(diff);
}

EncVectorPtr HEApproxOps::entropy(const std::vector<EncVectorPtr>& probabilities)
{
    if (probabilities.empty()) {
        throw std::invalid_argument("entropy requires at least one probability vector");
    }

    constexpr double inv_ln2 = 1.4426950408889634;
    auto result = constant_like(probabilities.front(), 0.0);
    for (const auto& p : probabilities) {
        auto log2_p = backend_->mul_plain(log(p), {inv_ln2});
        auto term = backend_->mul(p, log2_p);
        result = backend_->sub(result, term);
    }
    return result;
}

EncVectorPtr HEApproxOps::information_gain(
    const EncVectorPtr& parent_entropy,
    const std::vector<EncVectorPtr>& child_weights,
    const std::vector<EncVectorPtr>& child_entropies)
{
    if (child_weights.size() != child_entropies.size()) {
        throw std::invalid_argument("child weights and child entropies must have the same length");
    }
    if (child_weights.empty()) {
        throw std::invalid_argument("information gain requires at least one child");
    }

    auto weighted_children = constant_like(parent_entropy, 0.0);
    for (std::size_t i = 0; i < child_weights.size(); ++i) {
        weighted_children = backend_->add(
            weighted_children,
            backend_->mul(child_weights[i], child_entropies[i]));
    }
    return backend_->sub(parent_entropy, weighted_children);
}

EncVectorPtr HEApproxOps::sum_slots(const EncVectorPtr& x, std::size_t count)
{
    if (count == 0 || count > x->size()) {
        throw std::invalid_argument("sum_slots count must be between 1 and the vector size");
    }

    auto result = x;
    for (std::size_t step = 1; step < count; step <<= 1) {
        result = backend_->add(result, backend_->rotate(result, static_cast<int>(step)));
    }
    return result;
}

EncVectorPtr HEApproxOps::constant_like(const EncVectorPtr& x, double value)
{
    return backend_->encrypt(std::vector<double>(x->size(), value));
}

}  // namespace ccc::he
