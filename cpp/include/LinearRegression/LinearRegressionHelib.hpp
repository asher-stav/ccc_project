#pragma once

#include <helib/helib.h>
#include <vector>
#include <stdexcept>

namespace ccc {

class LinearRegressionHelib {
public:
    LinearRegressionHelib(const helib::Context& context,
                          const std::vector<double>& weights,
                          double bias);

    helib::Ctxt predict(const helib::Ctxt& encrypted_features);

private:
    const helib::Context& _context;
    const std::vector<double> _weights;
    const double _bias;
    helib::Ptxt<helib::CKKS> _encoded_weights;
    helib::Ptxt<helib::CKKS> _encoded_bias;
};

} // namespace ccc
