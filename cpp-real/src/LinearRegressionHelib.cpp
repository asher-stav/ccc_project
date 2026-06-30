#include "LinearRegressionHelib.hpp"
#include <complex>

namespace ccc {

LinearRegressionHelib::LinearRegressionHelib(const helib::Context& context)
    : _context(context)
{
}

helib::Ctxt LinearRegressionHelib::predict(
    const helib::Ctxt& encrypted_features,
    const std::vector<double>& weights,
    double bias)
{
    if (weights.empty()) {
        throw std::invalid_argument("Weights vector cannot be empty");
    }

    std::size_t feature_count = weights.size();
    if (feature_count > _context.getEA().size()) {
        throw std::invalid_argument("Number of weights exceeds CKKS slot count");
    }

    // 1. Encode the weights
    std::vector<std::complex<double>> vec_weights(_context.getEA().size(), 0.0);
    for (std::size_t i = 0; i < feature_count; ++i) {
        vec_weights[i] = weights[i];
    }
    helib::Ptxt<helib::CKKS> plain_weights(_context, vec_weights);

    // 2. Multiply features by weights (element-wise)
    helib::Ctxt result = encrypted_features;
    result *= plain_weights;
    
    // 3. Rescale (HElib handles rescaling automatically behind the scenes for CKKS)

    // 4. Sum the slots to get the dot product
    // We perform a binary tree reduction: shift and add.
    helib::Ctxt sum_ct = result;
    std::size_t steps = 1;
    while (steps < feature_count) {
        helib::Ctxt rotated = sum_ct;
        _context.getEA().rotate(rotated, -static_cast<long>(steps));
        sum_ct += rotated;
        steps <<= 1;
    }

    // 5. Add the bias
    std::vector<std::complex<double>> vec_bias(_context.getEA().size(), bias);
    helib::Ptxt<helib::CKKS> plain_bias(_context, vec_bias);
    sum_ct += plain_bias;

    // The prediction (dot product + bias) is now computed
    return sum_ct;
}

} // namespace ccc
