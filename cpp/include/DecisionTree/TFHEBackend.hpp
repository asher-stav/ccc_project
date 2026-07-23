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
    // Initialize with a minimum security parameter (e.g., 128)
    explicit TFHEBackend(int minimum_lambda = 128);
    ~TFHEBackend();

    EncBitsPtr encrypt_integer(int32_t value, int bit_size);
    int32_t decrypt_integer(const EncBitsPtr& encrypted_bits);

    const TFheGateBootstrappingCloudKeySet* get_cloud_key() const;

private:
    TFheGateBootstrappingParameterSet* _params;
    TFheGateBootstrappingSecretKeySet* _secret_key;
    const TFheGateBootstrappingCloudKeySet* _cloud_key;
};

} // namespace tfhe
} // namespace ccc
