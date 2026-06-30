#pragma once

#include <seal/seal.h>
#include <vector>
#include <memory>
#include <cstddef>

namespace ccc {

class LinearRegressionSeal {
public:
    /**
     * @brief Initializes the server with the SEAL encryption parameters and keys used by the client.
     * @param parms The SEAL encryption parameters (CKKS scheme).
     * @param galois_keys The Galois keys provided by the client, required for rotating the ciphertext to sum the slots.
     */
    LinearRegressionSeal(const seal::EncryptionParameters& parms, const seal::GaloisKeys& galois_keys);

    /**
     * @brief Performs inference for a linear regression model on encrypted data.
     * 
     * @param encrypted_features A ciphertext containing the input features packed into slots.
     * @param weights The plaintext model weights (should match the number of features).
     * @param bias The plaintext bias.
     * @return seal::Ciphertext The predicted value, located in the 0-th slot of the returned ciphertext.
     */
    seal::Ciphertext predict(
        const seal::Ciphertext& encrypted_features,
        const std::vector<double>& weights,
        double bias);

private:
    std::shared_ptr<seal::SEALContext> _context;
    std::unique_ptr<seal::CKKSEncoder> _encoder;
    std::unique_ptr<seal::Evaluator> _evaluator;
    seal::GaloisKeys _galois_keys;
};

} // namespace ccc
