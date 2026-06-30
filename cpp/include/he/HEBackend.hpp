#pragma once

#include "he/HETypes.hpp"

#include <memory>
#include <vector>

namespace ccc::he {

class HEBackend {
public:
    virtual ~HEBackend() = default;

    virtual EncVectorPtr encrypt(const std::vector<double>& values) = 0;
    virtual std::vector<double> decrypt(const EncVectorPtr& value) = 0;

    virtual EncVectorPtr add(const EncVectorPtr& a, const EncVectorPtr& b) = 0;
    virtual EncVectorPtr sub(const EncVectorPtr& a, const EncVectorPtr& b) = 0;
    virtual EncVectorPtr mul(const EncVectorPtr& a, const EncVectorPtr& b) = 0;

    virtual EncVectorPtr add_plain(const EncVectorPtr& a, const std::vector<double>& plain) = 0;
    virtual EncVectorPtr sub_plain(const EncVectorPtr& a, const std::vector<double>& plain) = 0;
    virtual EncVectorPtr mul_plain(const EncVectorPtr& a, const std::vector<double>& plain) = 0;

    virtual EncVectorPtr rotate(const EncVectorPtr& a, int steps) = 0;
    virtual EncVectorPtr negate(const EncVectorPtr& a) = 0;

    virtual std::size_t slot_count() const = 0;
};

}  // namespace ccc::he
