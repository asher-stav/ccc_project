#include "tfhe/TFHEBackend.hpp"
#include <nlohmann/json.hpp>
#include <stdexcept>

using json = nlohmann::json;

namespace ccc::tfhe {

struct FHETreeNode {
    bool is_leaf;
    int feature_idx;
    int32_t threshold;
    int32_t leaf_value;
    std::shared_ptr<FHETreeNode> left;
    std::shared_ptr<FHETreeNode> right;
};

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

/**
 * 1. HELPER: Helper function to build a hardcoded tree structure for testing.
 * Structure built:
 * [Feature 0 >= 10]
 * /        \
 * [Feature 1 >= 5]     (Leaf: 0)
 * /       \
 * (Leaf: 1)  (Leaf: 2)
 */
std::shared_ptr<FHETreeNode> build_mock_tree() {
    // Root node
    auto root = std::make_shared<FHETreeNode>();
    root->is_leaf = false;
    root->feature_idx = 0;
    root->threshold = 10;

    // Left child of root
    auto left_child = std::make_shared<FHETreeNode>();
    left_child->is_leaf = false;
    left_child->feature_idx = 1;
    left_child->threshold = 5;

    // Leaves for left child
    auto leaf_1 = std::make_shared<FHETreeNode>();
    leaf_1->is_leaf = true;
    leaf_1->leaf_value = 1;
    
    auto leaf_2 = std::make_shared<FHETreeNode>();
    leaf_2->is_leaf = true;
    leaf_2->leaf_value = 2;

    left_child->left = leaf_1;
    left_child->right = leaf_2;

    // Right child of root (Leaf)
    auto right_leaf = std::make_shared<FHETreeNode>();
    right_leaf->is_leaf = true;
    right_leaf->leaf_value = 0;

    root->left = left_child;
    root->right = right_leaf;

    return root;
}

std::shared_ptr<FHETreeNode> TFHEBackend::parse_json_node(const nlohmann::json& j) {
    auto node = std::make_shared<FHETreeNode>();
    node->is_leaf = j.at("is_leaf").get<bool>();

    if (node->is_leaf) {
        node->leaf_value = j.at("leaf_value").get<int32_t>();
        node->left = nullptr;
        node->right = nullptr;
    } else {
        node->feature_idx = j.at("feature_idx").get<int>();
        node->threshold = j.at("threshold").get<int32_t>();
        node->left = parse_json_node(j.at("left"));
        node->right = parse_json_node(j.at("right"));
    }
    return node;
}

// 1. Save the tree structure dynamically into memory
void TFHEBackend::load_tree(const std::string& json_str) {
    try {
        auto parsed_json = json::parse(json_str);
        current_tree_root_ = parse_json_node(parsed_json);
    } catch (const std::exception& e) {
        throw std::runtime_error(std::string("Failed to parse tree layout JSON: ") + e.what());
    }
}

/**
 * 2. CORE INFERENCE ENGINE: Recursively evaluates the tree over encrypted inputs.
 * @param node The current position in the tree node topology
 * @param encrypted_features A vector of encrypted feature bits arrays passed from client
 * @param bit_size The word bit width configuration (e.g., 8-bit)
 */
EncBitsPtr TFHEBackend::evaluate_tree_recursive(
    const std::shared_ptr<FHETreeNode>& node,
    const std::vector<EncBitsPtr>& encrypted_features,
    int bit_size) 
{
    // Base Case: If we hit a leaf, encrypt its raw constant value on the fly
    if (node->is_leaf) {
        return encrypt_integer(node->leaf_value, bit_size);
    }

    // Step A: Encrypt the node's hardcoded threshold value
    EncBitsPtr enc_threshold = encrypt_integer(node->threshold, bit_size);

    // Step B: Pull out the user's corresponding encrypted feature
    const EncBitsPtr& enc_feature = encrypted_features[node->feature_idx];

    // Step C: Execute our homomorphic relational comparison (Is Feature >= Threshold?)
    // This returns a single encrypted evaluation bit (1 for True, 0 for False)
    EncBitsPtr condition_bit = compare_greater_or_equal(enc_feature, enc_threshold);

    // Step D: Recursively compute both the Left branch and the Right branch down the graph
    EncBitsPtr left_path_result = evaluate_tree_recursive(node->left, encrypted_features, bit_size);
    EncBitsPtr right_path_result = evaluate_tree_recursive(node->right, encrypted_features, bit_size);

    // Step E: Use a homomorphic MUX gate to select the matching path result blindly
    // If condition_bit is 1 -> choices left_path_result, else choices right_path_result
    return homomorphic_mux(condition_bit, left_path_result, right_path_result);
}

/**
 * Public Entry point function exposed via Pybind11 module bindings
 */
EncBitsPtr TFHEBackend::inference_tree(const std::vector<EncBitsPtr>& encrypted_features, int bit_size) {
    if(!current_tree_root_) {
        throw std::runtime_error("Decision tree not loaded. Call load_tree() first.");
    }
    
    // Execute tree evaluation starting from the root node
    return evaluate_tree_recursive(current_tree_root_, encrypted_features, bit_size);
}

} // namespace ccc::tfhe