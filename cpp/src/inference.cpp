#include "he/HelibBackend.hpp"
#include "he/HEApproxOps.hpp"
#include <vector>

namespace ccc::he {

    // Operates entirely on your internal C++ abstraction layer
    EncVectorPtr run_linear_regression(
        const std::shared_ptr<HelibBackend>& backend,
        HEApproxOps& approx,
        const EncVectorPtr& features,
        const std::vector<double>& weights,
        double bias)
    {
        auto weighted = backend->mul_plain(features, weights);
        auto dot_product = approx.sum_slots(weighted, weights.size());
        return backend->add_plain(dot_product, {bias});
    }

} // namespace ccc::he