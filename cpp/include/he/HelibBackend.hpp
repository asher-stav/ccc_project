#pragma once

#include "he/HEBackend.hpp"

#include <helib/helib.h>

#include <memory>
#include <vector>

namespace ccc::he {

class HelibEncVector final : public EncVector {
public:
    HelibEncVector(helib::Ctxt ciphertext, std::size_t logical_size);

    helib::Ctxt ciphertext;

    std::size_t size() const override;
    std::string backend_name() const override;

private:
    std::size_t logical_size_;
};

class HelibBackend final : public HEBackend {
public:
    explicit HelibBackend(const HEConfig& config = HEConfig{});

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
    const HelibEncVector& as_helib(const EncVectorPtr& value) const;
    void encode_plain(const std::vector<double>& values, helib::Ptxt<helib::CKKS>& ptxt, std::size_t logical_size) const;

    HEConfig config_;
    std::unique_ptr<helib::Context> context_;
    std::unique_ptr<helib::SecKey> secret_key_;
    const helib::PubKey* public_key_;
};

}  // namespace ccc::he
