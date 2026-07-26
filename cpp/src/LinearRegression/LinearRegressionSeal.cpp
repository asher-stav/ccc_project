#include "LinearRegressionSeal.hpp"
#include <stdexcept>

namespace ccc {

LinearRegressionSeal::LinearRegressionSeal(const seal::EncryptionParameters& parms, 
                                           const seal::GaloisKeys& galois_keys,
                                           const std::vector<double>& weights,
                                           double bias)
    : _galois_keys(galois_keys), _weights(weights), _bias(bias)
{
    if (weights.empty()) {
        throw std::invalid_argument("Weights vector cannot be empty");
    }

    _context = std::make_shared<seal::SEALContext>(parms);
    if (!_context->parameters_set()) {
        throw std::invalid_argument("Invalid Microsoft SEAL CKKS parameters");
    }

    _encoder = std::make_unique<seal::CKKSEncoder>(*_context);
    _evaluator = std::make_unique<seal::Evaluator>(*_context);

    if (_weights.size() > _encoder->slot_count()) {
        throw std::invalid_argument("Number of weights exceeds CKKS slot count");
    }
}

seal::Ciphertext LinearRegressionSeal::predict(const seal::Ciphertext& encrypted_features)
{
    std::size_t feature_count = _weights.size();

    seal::Plaintext plain_weights;
    double scale = encrypted_features.scale();
    seal::parms_id_type parms_id = encrypted_features.parms_id();
    _encoder->encode(_weights, parms_id, scale, plain_weights);

    seal::Ciphertext result;
    _evaluator->multiply_plain(encrypted_features, plain_weights, result);
    
    // rescale result which reduces the noise and scales down the message to prevent overflow
    _evaluator->rescale_to_next_inplace(result);

    // sum by performing binary tree reduction: shift and add
    std::size_t steps = 1;
    while (steps < feature_count) {
        seal::Ciphertext rotated;
        _evaluator->rotate_vector(result, static_cast<int>(steps), _galois_keys, rotated);
        _evaluator->add_inplace(result, rotated);
        steps <<= 1;
    }

    seal::Plaintext plain_bias;
    _encoder->encode(_bias, result.parms_id(), result.scale(), plain_bias);
    
    _evaluator->add_plain_inplace(result, plain_bias);

    return result;
}

} // namespace ccc
