#pragma once

#include "he/HEBackend.hpp"

#include <memory>
#include <vector>

namespace ccc::he {

class HEApproxOps {
public:
    explicit HEApproxOps(std::shared_ptr<HEBackend> backend);

    EncVectorPtr polynomial_eval(const EncVectorPtr& x, const std::vector<double>& coeffs);
    EncVectorPtr reciprocal(const EncVectorPtr& x);
    EncVectorPtr divide(const EncVectorPtr& numerator, const EncVectorPtr& denominator);
    EncVectorPtr log(const EncVectorPtr& x);
    EncVectorPtr sigmoid(const EncVectorPtr& x);
    EncVectorPtr compare_greater(const EncVectorPtr& a, const EncVectorPtr& b);
    EncVectorPtr entropy(const std::vector<EncVectorPtr>& probabilities);
    EncVectorPtr information_gain(
        const EncVectorPtr& parent_entropy,
        const std::vector<EncVectorPtr>& child_weights,
        const std::vector<EncVectorPtr>& child_entropies);
    EncVectorPtr sum_slots(const EncVectorPtr& x, std::size_t count);

private:
    EncVectorPtr constant_like(const EncVectorPtr& x, double value);

    std::shared_ptr<HEBackend> backend_;
};

}  // namespace ccc::he
