#pragma once

#include "openfhe.h"
#include <vector>
#include <stdexcept>

namespace ccc {

class LinearRegressionOpenFHE {
public:
    /**
     * @brief Initializes the server with the OpenFHE CryptoContext used by the client.
     * @param context The OpenFHE CryptoContext (CKKS scheme).
     */
    LinearRegressionOpenFHE(lbcrypto::CryptoContext<lbcrypto::DCRTPoly> context);

    /**
     * @brief Performs inference for a linear regression model on encrypted data using OpenFHE.
     * * @param encrypted_features A ciphertext containing the input features packed into slots.
     * @param weights The plaintext model weights (should match the number of features).
     * @param bias The plaintext bias.
     * @return lbcrypto::Ciphertext<lbcrypto::DCRTPoly> The predicted value ciphertext.
     */
    lbcrypto::Ciphertext<lbcrypto::DCRTPoly> predict(
        const lbcrypto::Ciphertext<lbcrypto::DCRTPoly>& encrypted_features,
        const std::vector<double>& weights,
        double bias);

private:
    lbcrypto::CryptoContext<lbcrypto::DCRTPoly> _context;
};

} // namespace ccc