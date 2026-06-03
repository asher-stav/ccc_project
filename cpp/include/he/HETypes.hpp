#pragma once

#include <cstddef>
#include <memory>
#include <string>
#include <vector>

namespace ccc::he {

struct HEConfig {
    // Controls polynomial ring size, one ciphertext can pack up to 8192 real values
    std::size_t poly_modulus_degree = 16384;
    
    // The scale is 2^40 which controls the numerical precision
    int scale_bits = 40;
    
    // Defines the CKKS modulus chain which gives the computational depth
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
