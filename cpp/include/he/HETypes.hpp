#pragma once

#include <cstddef>
#include <memory>
#include <string>
#include <vector>

namespace ccc::he {

struct HEConfig {
    std::size_t poly_modulus_degree = 16384;
    int scale_bits = 40;
    std::vector<int> coeff_modulus_bits = {50, 40, 40, 40, 40, 40, 40, 40, 40, 50};
};

class EncVector {
public:
    virtual ~EncVector() = default;
    virtual std::size_t size() const = 0;
    virtual std::string backend_name() const = 0;
};

using EncVectorPtr = std::shared_ptr<EncVector>;

}  // namespace ccc::he
