#pragma once

#include <helib/helib.h>
#include <vector>
#include <stdexcept>

namespace ccc {

class LinearRegressionHelib {
public:
    /**
     * @brief Initializes the server with the HElib context used by the client.
     * @param context The HElib context (CKKS scheme).
     */
    LinearRegressionHelib(const helib::Context& context);

    /**
     * @brief Performs inference for a linear regression model on encrypted data using HElib.
     * 
     * @param encrypted_features A ciphertext containing the input features packed into slots.
     * @param weights The plaintext model weights (should match the number of features).
     * @param bias The plaintext bias.
     * @return helib::Ctxt The predicted value.
     */
    helib::Ctxt predict(
        const helib::Ctxt& encrypted_features,
        const std::vector<double>& weights,
        double bias);

private:
    const helib::Context& _context;
};

} // namespace ccc
