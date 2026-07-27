#include "LinearRegressionHelib.hpp"
#include <complex>

namespace ccc {

LinearRegressionHelib::LinearRegressionHelib(const helib::Context& context,
                                             const std::vector<double>& weights,
                                             double bias)
    : _context(context), _weights(weights), _bias(bias) {
    if (_weights.empty()) {
        throw std::invalid_argument("Weights vector cannot be empty");
    }
    if (_weights.size() > _context.getEA().size()) {
        throw std::invalid_argument("Number of weights exceeds CKKS slot count");
    }

    std::size_t feature_count = _weights.size();
    std::vector<std::complex<double>> vec_weights(_context.getEA().size(), 0);
    for (std::size_t i = 0; i < feature_count; ++i) {
        vec_weights[i] = _weights[i];
    }
    _encoded_weights = helib::Ptxt<helib::CKKS>(_context, vec_weights);

    std::vector<std::complex<double>> vec_bias(_context.getEA().size(), _bias);
    _encoded_bias = helib::Ptxt<helib::CKKS>(_context, vec_bias);
}

helib::Ctxt LinearRegressionHelib::predict(const helib::Ctxt& encrypted_features) {
    std::size_t feature_count = _weights.size();

    helib::Ctxt result = encrypted_features;
    result *= _encoded_weights;

    // sum by performing binary tree reduction: shift and add
    int steps = 1;
    while (steps < feature_count) {
        helib::Ctxt rotated = result;
        _context.getEA().rotate(rotated, -steps);
        result += rotated;
        steps <<= 1;
    }

    result += _encoded_bias;

    return result;
}

} // namespace ccc
