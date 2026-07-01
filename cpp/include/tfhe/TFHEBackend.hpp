#pragma once

#include <tfhe/tfhe.h>
#include <tfhe/tfhe_io.h>
#include <memory>
#include <vector>
#include <stdexcept>
#include <nlohmann/json.hpp>

namespace ccc::tfhe {

// Wrapper for an array of TFHE ciphertexts (representing an integer/value in bits)
class TFHEEncryptedBits {
public:
    TFHEEncryptedBits(int num_bits);
    ~TFHEEncryptedBits();

    LweSample* ciphertexts;
    int num_bits;
};

using EncBitsPtr = std::shared_ptr<TFHEEncryptedBits>;
struct FHETreeNode; // Forward declaration for tree node structure

class TFHEBackend {
public:
    // Initialize with a minimum security parameter (e.g., 110)
    explicit TFHEBackend(int minimum_lambda = 110);
    ~TFHEBackend();

    // Core Cryptographic Operations
    EncBitsPtr encrypt_integer(int32_t value, int bit_size);
    int32_t decrypt_integer(const EncBitsPtr& encrypted_bits);

    // Gate Operations (Cloud execution)
    EncBitsPtr homomorphic_mux(const EncBitsPtr& condition_bit, const EncBitsPtr& true_val, const EncBitsPtr& false_val);
    EncBitsPtr compare_greater_or_equal(const EncBitsPtr& a, const EncBitsPtr& b);

    void load_tree(const std::string& json_tree); // Load decision tree from JSON representation
    EncBitsPtr inference_tree(const std::vector<EncBitsPtr>& encrypted_features, int bit_size);

private:
    TFheGateBootstrappingParameterSet* params_;
    TFheGateBootstrappingSecretKeySet* secret_key_;
    const TFheGateBootstrappingCloudKeySet* cloud_key_;

    std::shared_ptr<FHETreeNode> current_tree_root_; // Root of the decision tree structure

    std::shared_ptr<FHETreeNode> parse_json_node(const nlohmann::json& json_data); // Helper to construct tree from JSON

    EncBitsPtr evaluate_tree_recursive(
        const std::shared_ptr<FHETreeNode>& node,
        const std::vector<EncBitsPtr>& encrypted_features,
        int bit_size
    );
};

} // namespace ccc::tfhe