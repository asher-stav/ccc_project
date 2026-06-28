#include "LinearRegressionServer.hpp"
#include <stdexcept>

namespace ccc {

LinearRegressionSeal::LinearRegressionSeal(const seal::EncryptionParameters& parms, const seal::GaloisKeys& galois_keys)
    : _galois_keys(galois_keys)
{
    _context = std::make_shared<seal::SEALContext>(parms);
    if (!_context->parameters_set()) {
        throw std::invalid_argument("Invalid Microsoft SEAL CKKS parameters");
    }

    _encoder = std::make_unique<seal::CKKSEncoder>(*_context);
    _evaluator = std::make_unique<seal::Evaluator>(*_context);
}

seal::Ciphertext LinearRegressionSeal::predict(
    const seal::Ciphertext& encrypted_features,
    const std::vector<double>& weights,
    double bias)
{
    if (weights.empty()) {
        throw std::invalid_argument("Weights vector cannot be empty");
    }

    std::size_t feature_count = weights.size();
    if (feature_count > _encoder->slot_count()) {
        throw std::invalid_argument("Number of weights exceeds CKKS slot count");
    }

    // 1. Encode the weights
    seal::Plaintext plain_weights;
    // We use the same scale and parms_id as the encrypted features
    double scale = encrypted_features.scale();
    seal::parms_id_type parms_id = encrypted_features.parms_id();
    
    // CKKSEncoder::encode takes the vector and encodes it starting at slot 0.
    _encoder->encode(weights, parms_id, scale, plain_weights);

    // 2. Multiply features by weights (element-wise)
    seal::Ciphertext result;
    _evaluator->multiply_plain(encrypted_features, plain_weights, result);
    
    // 3. Rescale
    // This reduces the noise and scales down the message to prevent overflow
    _evaluator->rescale_to_next_inplace(result);

    // 4. Sum the slots to get the dot product
    // We perform a binary tree reduction: shift and add.
    seal::Ciphertext sum_ct = result;
    std::size_t steps = 1;
    while (steps < feature_count) {
        seal::Ciphertext rotated;
        _evaluator->rotate_vector(sum_ct, static_cast<int>(steps), _galois_keys, rotated);
        _evaluator->add_inplace(sum_ct, rotated);
        steps <<= 1;
    }

    // 5. Add the bias
    // After rescaling, the scale and parms_id of `sum_ct` have changed.
    seal::Plaintext plain_bias;
    _encoder->encode(bias, sum_ct.parms_id(), sum_ct.scale(), plain_bias);
    
    _evaluator->add_plain_inplace(sum_ct, plain_bias);

    // The prediction (dot product + bias) is now in slot 0 of `sum_ct`.
    return sum_ct;
}

} // namespace ccc
