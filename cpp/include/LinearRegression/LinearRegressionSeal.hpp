#pragma once

#include <seal/seal.h>
#include <vector>
#include <memory>
#include <cstddef>

namespace ccc {

class LinearRegressionSeal {
public:
    LinearRegressionSeal(const seal::EncryptionParameters& parms, 
                         const seal::GaloisKeys& galois_keys,
                         const std::vector<double>& weights,
                         double bias);

    seal::Ciphertext predict(const seal::Ciphertext& encrypted_features);

private:
    std::shared_ptr<seal::SEALContext> _context;
    std::unique_ptr<seal::CKKSEncoder> _encoder;
    std::unique_ptr<seal::Evaluator> _evaluator;
    seal::GaloisKeys _galois_keys;
    const std::vector<double> _weights;
    const double _bias;
};

} // namespace ccc
