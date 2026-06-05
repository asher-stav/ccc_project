#include "he/SealBackend.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <utility>

namespace ccc::he {
namespace {

std::size_t checked_size(const EncVectorPtr& a, const EncVectorPtr& b)
{
    if (a->size() != b->size()) {
        throw std::invalid_argument("encrypted vectors must have the same logical size");
    }
    return a->size();
}

}  // namespace

SealEncVector::SealEncVector(seal::Ciphertext ciphertext, std::size_t logical_size)
    : ciphertext(std::move(ciphertext)), logical_size_(logical_size)
{
}

std::size_t SealEncVector::size() const
{
    return logical_size_;
}

std::string SealEncVector::backend_name() const
{
    return "seal";
}

SealBackend::SealBackend(const HEConfig& config)
    : config_(config), scale_(std::pow(2.0, config.scale_bits))
{
    seal::EncryptionParameters parms(seal::scheme_type::ckks);
    parms.set_poly_modulus_degree(config_.poly_modulus_degree);
    parms.set_coeff_modulus(
        seal::CoeffModulus::Create(this->config_.poly_modulus_degree, this->config_.coeff_modulus_bits));

    this->context_ = std::make_shared<seal::SEALContext>(parms);
    if (!context_->parameters_set()) {
        throw std::invalid_argument("invalid Microsoft SEAL CKKS parameters");
    }

    seal::KeyGenerator keygen(*context_);
    secret_key_ = keygen.secret_key();
    keygen.create_public_key(public_key_);
    keygen.create_relin_keys(relin_keys_);
    keygen.create_galois_keys(galois_keys_);

    encoder_ = std::make_unique<seal::CKKSEncoder>(*context_);
    encryptor_ = std::make_unique<seal::Encryptor>(*context_, public_key_);
    decryptor_ = std::make_unique<seal::Decryptor>(*context_, secret_key_);
    evaluator_ = std::make_unique<seal::Evaluator>(*context_);
}

EncVectorPtr SealBackend::encrypt(const std::vector<double>& values)
{
    if (values.empty()) {
        throw std::invalid_argument("cannot encrypt an empty vector");
    }
    if (values.size() > slot_count()) {
        throw std::invalid_argument("input vector is larger than the CKKS slot count");
    }

    seal::Plaintext plain;
    encoder_->encode(values, scale_, plain);

    seal::Ciphertext encrypted;
    encryptor_->encrypt(plain, encrypted);
    return std::make_shared<SealEncVector>(std::move(encrypted), values.size());
}

std::vector<double> SealBackend::decrypt(const EncVectorPtr& value)
{
    const auto& seal_value = as_seal(value);

    seal::Plaintext plain;
    decryptor_->decrypt(seal_value.ciphertext, plain);

    std::vector<double> decoded;
    encoder_->decode(plain, decoded);
    decoded.resize(seal_value.size());
    return decoded;
}

EncVectorPtr SealBackend::add(const EncVectorPtr& a, const EncVectorPtr& b)
{
    const auto size = checked_size(a, b);
    auto lhs = as_seal(a).ciphertext;
    auto rhs = as_seal(b).ciphertext;
    align_ciphertexts(lhs, rhs);
    align_scales(lhs, rhs);

    seal::Ciphertext result;
    evaluator_->add(lhs, rhs, result);
    result.scale() = lhs.scale();
    return std::make_shared<SealEncVector>(std::move(result), size);
}

EncVectorPtr SealBackend::sub(const EncVectorPtr& a, const EncVectorPtr& b)
{
    const auto size = checked_size(a, b);
    auto lhs = as_seal(a).ciphertext;
    auto rhs = as_seal(b).ciphertext;
    align_ciphertexts(lhs, rhs);
    align_scales(lhs, rhs);

    seal::Ciphertext result;
    evaluator_->sub(lhs, rhs, result);
    result.scale() = lhs.scale();
    return std::make_shared<SealEncVector>(std::move(result), size);
}

EncVectorPtr SealBackend::mul(const EncVectorPtr& a, const EncVectorPtr& b)
{
    const auto size = checked_size(a, b);
    auto lhs = as_seal(a).ciphertext;
    auto rhs = as_seal(b).ciphertext;
    align_ciphertexts(lhs, rhs);

    seal::Ciphertext result;
    evaluator_->multiply(lhs, rhs, result);
    evaluator_->relinearize_inplace(result, relin_keys_);
    evaluator_->rescale_to_next_inplace(result);
    result.scale() = scale_;
    return std::make_shared<SealEncVector>(std::move(result), size);
}

EncVectorPtr SealBackend::add_plain(const EncVectorPtr& a, const std::vector<double>& plain)
{
    const auto& encrypted = as_seal(a).ciphertext;
    auto encoded = encode_plain(plain, encrypted.parms_id(), encrypted.scale(), a->size());

    seal::Ciphertext result;
    evaluator_->add_plain(encrypted, encoded, result);
    result.scale() = encrypted.scale();
    return std::make_shared<SealEncVector>(std::move(result), a->size());
}

EncVectorPtr SealBackend::sub_plain(const EncVectorPtr& a, const std::vector<double>& plain)
{
    const auto& encrypted = as_seal(a).ciphertext;
    auto encoded = encode_plain(plain, encrypted.parms_id(), encrypted.scale(), a->size());

    seal::Ciphertext result;
    evaluator_->sub_plain(encrypted, encoded, result);
    result.scale() = encrypted.scale();
    return std::make_shared<SealEncVector>(std::move(result), a->size());
}

EncVectorPtr SealBackend::mul_plain(const EncVectorPtr& a, const std::vector<double>& plain)
{
    const auto& encrypted = as_seal(a).ciphertext;
    auto encoded = encode_plain(plain, encrypted.parms_id(), encrypted.scale(), a->size());

    seal::Ciphertext result;
    evaluator_->multiply_plain(encrypted, encoded, result);
    evaluator_->rescale_to_next_inplace(result);
    result.scale() = scale_;
    return std::make_shared<SealEncVector>(std::move(result), a->size());
}

EncVectorPtr SealBackend::rotate(const EncVectorPtr& a, int steps)
{
    const auto& encrypted = as_seal(a).ciphertext;

    seal::Ciphertext result;
    evaluator_->rotate_vector(encrypted, steps, galois_keys_, result);
    result.scale() = encrypted.scale();
    return std::make_shared<SealEncVector>(std::move(result), a->size());
}

EncVectorPtr SealBackend::negate(const EncVectorPtr& a)
{
    const auto& encrypted = as_seal(a).ciphertext;

    seal::Ciphertext result;
    evaluator_->negate(encrypted, result);
    result.scale() = encrypted.scale();
    return std::make_shared<SealEncVector>(std::move(result), a->size());
}

std::size_t SealBackend::slot_count() const
{
    return encoder_->slot_count();
}

const SealEncVector& SealBackend::as_seal(const EncVectorPtr& value) const
{
    if (!value) {
        throw std::invalid_argument("null encrypted vector");
    }
    const auto* seal_value = dynamic_cast<const SealEncVector*>(value.get());
    if (!seal_value) {
        throw std::invalid_argument("encrypted vector does not belong to the SEAL backend");
    }
    return *seal_value;
}

void SealBackend::align_ciphertexts(seal::Ciphertext& a, seal::Ciphertext& b) const
{
    if (a.parms_id() == b.parms_id()) {
        return;
    }

    const auto a_data = context_->get_context_data(a.parms_id());
    const auto b_data = context_->get_context_data(b.parms_id());
    if (!a_data || !b_data) {
        throw std::runtime_error("ciphertext is not valid for this SEAL context");
    }

    if (a_data->chain_index() > b_data->chain_index()) {
        evaluator_->mod_switch_to_inplace(a, b.parms_id());
    } else {
        evaluator_->mod_switch_to_inplace(b, a.parms_id());
    }
}

void SealBackend::align_scales(seal::Ciphertext& a, seal::Ciphertext& b) const
{
    const double target_scale = std::max(a.scale(), b.scale());
    a.scale() = target_scale;
    b.scale() = target_scale;
}

seal::Plaintext SealBackend::encode_plain(
    const std::vector<double>& values,
    const seal::parms_id_type& parms_id,
    double scale,
    std::size_t logical_size) const
{
    if (values.empty()) {
        throw std::invalid_argument("plain vector cannot be empty");
    }

    std::vector<double> normalized;
    if (values.size() == 1 && logical_size > 1) {
        normalized.assign(logical_size, values.front());
    } else {
        normalized = values;
    }

    if (normalized.size() != logical_size) {
        throw std::invalid_argument("plain vector must be scalar or match encrypted vector size");
    }

    seal::Plaintext plain;
    encoder_->encode(normalized, parms_id, scale, plain);
    return plain;
}

}  // namespace ccc::he
