#pragma once

#include "he/HEBackend.hpp"

#include <seal/seal.h>

#include <memory>
#include <vector>

namespace ccc::he {

class SealEncVector final : public EncVector {
public:
    SealEncVector(seal::Ciphertext ciphertext, std::size_t logical_size);

    seal::Ciphertext ciphertext;

    std::size_t size() const override;
    std::string backend_name() const override;

private:
    std::size_t logical_size_;
};

class SealBackend final : public HEBackend {
public:
    explicit SealBackend(const HEConfig& config = HEConfig{});

    EncVectorPtr encrypt(const std::vector<double>& values) override;
    std::vector<double> decrypt(const EncVectorPtr& value) override;

    EncVectorPtr add(const EncVectorPtr& a, const EncVectorPtr& b) override;
    EncVectorPtr sub(const EncVectorPtr& a, const EncVectorPtr& b) override;
    EncVectorPtr mul(const EncVectorPtr& a, const EncVectorPtr& b) override;

    EncVectorPtr add_plain(const EncVectorPtr& a, const std::vector<double>& plain) override;
    EncVectorPtr sub_plain(const EncVectorPtr& a, const std::vector<double>& plain) override;
    EncVectorPtr mul_plain(const EncVectorPtr& a, const std::vector<double>& plain) override;

    EncVectorPtr rotate(const EncVectorPtr& a, int steps) override;
    EncVectorPtr negate(const EncVectorPtr& a) override;

    std::size_t slot_count() const override;

private:
    const SealEncVector& as_seal(const EncVectorPtr& value) const;

    void align_ciphertexts(seal::Ciphertext& a, seal::Ciphertext& b) const;
    void align_scales(seal::Ciphertext& a, seal::Ciphertext& b) const;
    seal::Plaintext encode_plain(
        const std::vector<double>& values,
        const seal::parms_id_type& parms_id,
        double scale,
        std::size_t logical_size) const;

    HEConfig config_;
    double scale_;
    std::shared_ptr<seal::SEALContext> context_;
    seal::PublicKey public_key_;
    seal::SecretKey secret_key_;
    seal::RelinKeys relin_keys_;
    seal::GaloisKeys galois_keys_;
    std::unique_ptr<seal::CKKSEncoder> encoder_;
    std::unique_ptr<seal::Encryptor> encryptor_;
    std::unique_ptr<seal::Decryptor> decryptor_;
    std::unique_ptr<seal::Evaluator> evaluator_;
};

}  // namespace ccc::he
