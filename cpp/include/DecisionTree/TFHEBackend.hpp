#pragma once

#include <tfhe/tfhe.h>
#include <tfhe/tfhe_io.h>
#include <memory>
#include <vector>
#include <stdexcept>

namespace ccc {
namespace tfhe {

// Wrapper for an array of TFHE ciphertexts (representing an integer/value in bits)
class TFHEEncryptedBits {
public:
    TFHEEncryptedBits(int num_bits);
    ~TFHEEncryptedBits();

    LweSample* ciphertexts;
    int num_bits;
};

using EncBitsPtr = std::shared_ptr<TFHEEncryptedBits>;

class TFHEBackend {
public:
    // Initialize with a minimum security parameter (e.g., 110)
    explicit TFHEBackend(int minimum_lambda = 110);
    ~TFHEBackend();

    // Core Cryptographic Operations
    EncBitsPtr encrypt_integer(int32_t value, int bit_size);
    int32_t decrypt_integer(const EncBitsPtr& encrypted_bits);

    // Gate Operations (Cloud execution)
    EncBitsPtr homomorphic_mux(const EncBitsPtr& condition_bit, const EncBitsPtr& true_val, const EncBitsPtr& false_val);
    EncBitsPtr compare_greater_or_equal(const EncBitsPtr& a, const EncBitsPtr& b);
    EncBitsPtr compare_equal(const EncBitsPtr& a, const EncBitsPtr& b);

private:
    TFheGateBootstrappingParameterSet* params_;
    TFheGateBootstrappingSecretKeySet* secret_key_;
    const TFheGateBootstrappingCloudKeySet* cloud_key_;
};

} // namespace tfhe
} // namespace ccc
