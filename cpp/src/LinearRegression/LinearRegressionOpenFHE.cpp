#include "LinearRegressionOpenFHE.hpp"

namespace ccc {

LinearRegressionOpenFHE::LinearRegressionOpenFHE(lbcrypto::CryptoContext<lbcrypto::DCRTPoly> context)
    : _context(context)
{
}

lbcrypto::Ciphertext<lbcrypto::DCRTPoly> LinearRegressionOpenFHE::predict(
    const lbcrypto::Ciphertext<lbcrypto::DCRTPoly>& encrypted_features,
    const std::vector<double>& weights,
    double bias)
{
    if (weights.empty()) {
        throw std::invalid_argument("Weights vector cannot be empty");
    }

    size_t feature_count = weights.size();

    // 1. Encode the weights into a Packed CKKS Plaintext
    lbcrypto::Plaintext plain_weights = _context->MakeCKKSPackedPlaintext(weights);

    // 2. Multiply features by weights (element-wise)
    lbcrypto::Ciphertext<lbcrypto::DCRTPoly> result = _context->EvalMult(encrypted_features, plain_weights);
    
    // 3. Sum the slots to get the dot product (Binary tree reduction using EvalRotate)
    lbcrypto::Ciphertext<lbcrypto::DCRTPoly> sum_ct = result;
    size_t steps = 1;
    while (steps < feature_count) {
        auto rotated = _context->EvalRotate(sum_ct, steps);
        sum_ct = _context->EvalAdd(sum_ct, rotated);
        steps <<= 1;
    }

    // 4. Add the bias
    std::vector<double> bias_vec(feature_count, bias);
    lbcrypto::Plaintext plain_bias = _context->MakeCKKSPackedPlaintext(bias_vec);
    sum_ct = _context->EvalAdd(sum_ct, plain_bias);

    return sum_ct;
}

} // namespace ccc