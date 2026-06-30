#include "tfhe/TFHEBackend.hpp"

namespace ccc::tfhe {

TFHEEncryptedBits::TFHEEncryptedBits(int num_bits) : num_bits(num_bits) {
    // Note: Allocation requires the parameters, handled in the backend during encryption
    ciphertexts = nullptr;
}

TFHEEncryptedBits::~TFHEEncryptedBits() {
    if (ciphertexts) {
        delete_gate_bootstrapping_ciphertext_array(num_bits, ciphertexts);
    }
}

TFHEBackend::TFHEBackend(int minimum_lambda) {
    // 1. Generate Parameters
    params_ = new_default_gate_bootstrapping_parameters(minimum_lambda);
    
    // 2. Generate Secret Key
    secret_key_ = new_random_gate_bootstrapping_secret_keyset(params_);
    
    // 3. Extract Cloud Key (Public evaluatator key)
    cloud_key_ = &secret_key_->cloud;
}

TFHEBackend::~TFHEBackend() {
    delete_gate_bootstrapping_secret_keyset(secret_key_);
    delete_gate_bootstrapping_parameters(params_);
}

EncBitsPtr TFHEBackend::encrypt_integer(int32_t value, int bit_size) {
    auto result = std::make_shared<TFHEEncryptedBits>(bit_size);
    result->ciphertexts = new_gate_bootstrapping_ciphertext_array(bit_size, params_);
    
    for (int i = 0; i < bit_size; ++i) {
        int bit = (value >> i) & 1;
        bootsSymEncrypt(&result->ciphertexts[i], bit, secret_key_);    
    }
    return result;
}

int32_t TFHEBackend::decrypt_integer(const EncBitsPtr& encrypted_bits) {
    int32_t value = 0;
    for (int i = 0; i < encrypted_bits->num_bits; ++i) {
        int bit = bootsSymDecrypt(&encrypted_bits->ciphertexts[i], secret_key_);
        value |= (bit << i);
    }
    return value;
}

EncBitsPtr TFHEBackend::homomorphic_mux(const EncBitsPtr& condition_bit, const EncBitsPtr& true_val, const EncBitsPtr& false_val) {
    // Ensure both values have the same bit size
    int bit_size = true_val->num_bits;
    auto result = std::make_shared<TFHEEncryptedBits>(bit_size);
    result->ciphertexts = new_gate_bootstrapping_ciphertext_array(bit_size, params_);
    
    for (int i = 0; i < bit_size; ++i) {
        // bootsMUX(result, condition, if_true, if_false, cloud_key)
        bootsMUX(&result->ciphertexts[i], 
                 &condition_bit->ciphertexts[0], // The 1-bit condition
                 &true_val->ciphertexts[i], 
                 &false_val->ciphertexts[i], 
                 cloud_key_);
    }
    return result;
}

EncBitsPtr TFHEBackend::compare_greater_or_equal(const EncBitsPtr& a, const EncBitsPtr& b) {
    int bit_size = a->num_bits;
    
    // We only need 1 bit for the final true/false result
    auto result = std::make_shared<TFHEEncryptedBits>(1);
    result->ciphertexts = new_gate_bootstrapping_ciphertext_array(1, params_);
    
    // Temporary LweSamples for the circuit logic
    LweSample* carry = new_gate_bootstrapping_ciphertext_array(1, params_);
    LweSample* temp1 = new_gate_bootstrapping_ciphertext_array(1, params_);
    LweSample* temp2 = new_gate_bootstrapping_ciphertext_array(1, params_);
    
    // Initialize carry to 1 (for >= logic)
    bootsCONSTANT(carry, 1, cloud_key_);
    
    for (int i = 0; i < bit_size; ++i) {
        // XNOR to check if bits are equal
        bootsXNOR(temp1, &a->ciphertexts[i], &b->ciphertexts[i], cloud_key_);
        
        // MUX: if bits are equal, pass the carry. If not, pass bit A.
        bootsMUX(temp2, temp1, carry, &a->ciphertexts[i], cloud_key_);
        
        // Update carry for the next iteration
        bootsCOPY(carry, temp2, cloud_key_);
    }
    
    // The final carry is the result of the GTE comparison
    bootsCOPY(&result->ciphertexts[0], carry, cloud_key_);
    
    // Clean up memory
    delete_gate_bootstrapping_ciphertext_array(1, carry);
    delete_gate_bootstrapping_ciphertext_array(1, temp1);
    delete_gate_bootstrapping_ciphertext_array(1, temp2);
    
    return result;
}

} // namespace ccc::tfhe