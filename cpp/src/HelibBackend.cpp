#include "he/HelibBackend.hpp"

#include <stdexcept>
#include <numeric>
#include <complex>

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

HelibEncVector::HelibEncVector(helib::Ctxt ciphertext, std::size_t logical_size)
    : ciphertext(std::move(ciphertext)), logical_size_(logical_size)
{
}

std::size_t HelibEncVector::size() const
{
    return logical_size_;
}

std::string HelibEncVector::backend_name() const
{
    return "helib";
}

HelibBackend::HelibBackend(const HEConfig& config)
    : config_(config)
{
    long m = config.poly_modulus_degree * 2;
    long bits = std::accumulate(config.coeff_modulus_bits.begin(), config.coeff_modulus_bits.end(), 0);
    long c = 2;
    long precision = config.scale_bits;

    context_ = std::unique_ptr<helib::Context>(
        helib::ContextBuilder<helib::CKKS>()
            .m(m)
            .bits(bits)
            .precision(precision)
            .c(c)
            .buildPtr());

    secret_key_ = std::make_unique<helib::SecKey>(*context_);
    secret_key_->GenSecKey();
    helib::addSome1DMatrices(*secret_key_);

    public_key_ = secret_key_.get();
}

EncVectorPtr HelibBackend::encrypt(const std::vector<double>& values)
{
    if (values.empty()) {
        throw std::invalid_argument("cannot encrypt an empty vector");
    }
    if (values.size() > slot_count()) {
        throw std::invalid_argument("input vector is larger than the CKKS slot count");
    }

    std::vector<std::complex<double>> vec(slot_count(), 0.0);
    for (std::size_t i = 0; i < values.size(); ++i) {
        vec[i] = values[i];
    }
    helib::Ptxt<helib::CKKS> ptxt(*context_, vec);

    helib::Ctxt ctxt(*public_key_);
    public_key_->Encrypt(ctxt, ptxt);
    return std::make_shared<HelibEncVector>(std::move(ctxt), values.size());
}

std::vector<double> HelibBackend::decrypt(const EncVectorPtr& value)
{
    const auto& helib_value = as_helib(value);

    helib::Ptxt<helib::CKKS> ptxt(*context_);
    secret_key_->Decrypt(ptxt, helib_value.ciphertext);

    std::vector<double> decoded(helib_value.size());
    for (std::size_t i = 0; i < helib_value.size(); ++i) {
        decoded[i] = std::real(ptxt[i]);
    }
    return decoded;
}

EncVectorPtr HelibBackend::add(const EncVectorPtr& a, const EncVectorPtr& b)
{
    const auto size = checked_size(a, b);
    auto result_ctxt = as_helib(a).ciphertext;
    result_ctxt += as_helib(b).ciphertext;
    return std::make_shared<HelibEncVector>(std::move(result_ctxt), size);
}

EncVectorPtr HelibBackend::sub(const EncVectorPtr& a, const EncVectorPtr& b)
{
    const auto size = checked_size(a, b);
    auto result_ctxt = as_helib(a).ciphertext;
    result_ctxt -= as_helib(b).ciphertext;
    return std::make_shared<HelibEncVector>(std::move(result_ctxt), size);
}

EncVectorPtr HelibBackend::mul(const EncVectorPtr& a, const EncVectorPtr& b)
{
    const auto size = checked_size(a, b);
    auto result_ctxt = as_helib(a).ciphertext;
    result_ctxt *= as_helib(b).ciphertext;
    return std::make_shared<HelibEncVector>(std::move(result_ctxt), size);
}

void HelibBackend::encode_plain(const std::vector<double>& values, helib::Ptxt<helib::CKKS>& ptxt, std::size_t logical_size) const
{
    if (values.empty()) {
        throw std::invalid_argument("plain vector cannot be empty");
    }

    std::vector<std::complex<double>> vec(slot_count(), 0.0);
    if (values.size() == 1 && logical_size > 1) {
        for (std::size_t i = 0; i < logical_size; ++i) {
            vec[i] = values[0];
        }
    } else {
        if (values.size() != logical_size) {
            throw std::invalid_argument("plain vector must be scalar or match encrypted vector size");
        }
        for (std::size_t i = 0; i < logical_size; ++i) {
            vec[i] = values[i];
        }
    }
    ptxt = helib::Ptxt<helib::CKKS>(*context_, vec);
}

EncVectorPtr HelibBackend::add_plain(const EncVectorPtr& a, const std::vector<double>& plain)
{
    auto result_ctxt = as_helib(a).ciphertext;
    helib::Ptxt<helib::CKKS> ptxt(*context_);
    encode_plain(plain, ptxt, a->size());
    result_ctxt += ptxt;
    return std::make_shared<HelibEncVector>(std::move(result_ctxt), a->size());
}

EncVectorPtr HelibBackend::sub_plain(const EncVectorPtr& a, const std::vector<double>& plain)
{
    auto result_ctxt = as_helib(a).ciphertext;
    helib::Ptxt<helib::CKKS> ptxt(*context_);
    encode_plain(plain, ptxt, a->size());
    result_ctxt -= ptxt;
    return std::make_shared<HelibEncVector>(std::move(result_ctxt), a->size());
}

EncVectorPtr HelibBackend::mul_plain(const EncVectorPtr& a, const std::vector<double>& plain)
{
    auto result_ctxt = as_helib(a).ciphertext;
    helib::Ptxt<helib::CKKS> ptxt(*context_);
    encode_plain(plain, ptxt, a->size());
    result_ctxt *= ptxt;
    return std::make_shared<HelibEncVector>(std::move(result_ctxt), a->size());
}

EncVectorPtr HelibBackend::rotate(const EncVectorPtr& a, int steps)
{
    auto result_ctxt = as_helib(a).ciphertext;
    context_->getEA().rotate(result_ctxt, -steps);
    return std::make_shared<HelibEncVector>(std::move(result_ctxt), a->size());
}

EncVectorPtr HelibBackend::negate(const EncVectorPtr& a)
{
    auto result_ctxt = as_helib(a).ciphertext;
    result_ctxt.negate();
    return std::make_shared<HelibEncVector>(std::move(result_ctxt), a->size());
}

std::size_t HelibBackend::slot_count() const
{
    return context_->getEA().size();
}

const HelibEncVector& HelibBackend::as_helib(const EncVectorPtr& value) const
{
    if (!value) {
        throw std::invalid_argument("null encrypted vector");
    }
    const auto* helib_value = dynamic_cast<const HelibEncVector*>(value.get());
    if (!helib_value) {
        throw std::invalid_argument("encrypted vector does not belong to the HElib backend");
    }
    return *helib_value;
}

}  // namespace ccc::he
