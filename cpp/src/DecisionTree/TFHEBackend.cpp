#include "TFHEBackend.hpp"
#include <stdexcept>

namespace ccc {
namespace tfhe {

TFHEEncryptedBits::TFHEEncryptedBits(int num_bits) : num_bits(num_bits) {
    // actual ciphertexts will be provided during encryption
    ciphertexts = nullptr;
}

TFHEEncryptedBits::~TFHEEncryptedBits() {
    if (ciphertexts) {
        delete_gate_bootstrapping_ciphertext_array(num_bits, ciphertexts);
    }
}


TFHEBackend::TFHEBackend(int minimum_lambda) {
    // Create backend parameters
    _params = new_default_gate_bootstrapping_parameters(minimum_lambda);
    
    // Create secret key
    _secret_key = new_random_gate_bootstrapping_secret_keyset(_params);
    
    // Create public key
    _cloud_key = &_secret_key->cloud;
}

TFHEBackend::~TFHEBackend() {
    delete_gate_bootstrapping_secret_keyset(_secret_key);
    delete_gate_bootstrapping_parameters(_params);
}

EncBitsPtr TFHEBackend::encrypt_integer(int32_t value, int bit_size) {
    auto result = std::make_shared<TFHEEncryptedBits>(bit_size);
    result->ciphertexts = new_gate_bootstrapping_ciphertext_array(bit_size, _params);
    
    for (int i = 0; i < bit_size; i++) {
        int bit = (value >> i) & 1;
        bootsSymEncrypt(&result->ciphertexts[i], bit, _secret_key);    
    }
    return result;
}

int32_t TFHEBackend::decrypt_integer(const EncBitsPtr& encrypted_bits) {
    int32_t value = 0;
    for (int i = 0; i < encrypted_bits->num_bits; i++) {
        int bit = bootsSymDecrypt(&encrypted_bits->ciphertexts[i], _secret_key);
        value |= (bit << i);
    }
    return value;
}

const TFheGateBootstrappingCloudKeySet *TFHEBackend::get_cloud_key() const {
    return _cloud_key;
}

} // namespace tfhe
} // namespace ccc
