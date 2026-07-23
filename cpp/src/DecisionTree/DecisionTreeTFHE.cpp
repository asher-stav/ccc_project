#include "DecisionTreeTFHE.hpp"
#include <stdexcept>
#include <algorithm>

namespace ccc {

DecisionTreeTFHE::DecisionTreeTFHE(const TFheGateBootstrappingCloudKeySet* cloud_key,
                                   const std::vector<TreeNode>& tree_nodes, 
                                   int bit_size)
    : _cloud_key(cloud_key), _params(_cloud_key ? _cloud_key->params : nullptr),
      _tree_nodes(tree_nodes), _bit_size(bit_size) {
    if (_tree_nodes.empty()) {
        throw std::invalid_argument("Tree is empty");
    }
}

tfhe::EncBitsPtr DecisionTreeTFHE::predict(const std::vector<tfhe::EncBitsPtr>& encrypted_features, 
                                           const std::vector<std::vector<double>>& leaf_classes) {
    if (encrypted_features.empty()) {
        throw std::invalid_argument("No features provided");
    }
    
    return evaluate_subtree(0, encrypted_features, leaf_classes);
}

tfhe::EncBitsPtr DecisionTreeTFHE::make_const_int(int value) const {
    auto result = std::make_shared<ccc::tfhe::TFHEEncryptedBits>(_bit_size);
    result->ciphertexts = new_gate_bootstrapping_ciphertext_array(_bit_size, _params);

    unsigned int unsigned_val = static_cast<unsigned int>(value);
    for (int i = 0; i < _bit_size; i++) {
        int bit = (unsigned_val >> i) & 1;
        bootsCONSTANT(&result->ciphertexts[i], bit, _cloud_key);
    }

    return result;
}

tfhe::EncBitsPtr DecisionTreeTFHE::homomorphic_mux(const tfhe::EncBitsPtr &condition_bit, 
                                                   const tfhe::EncBitsPtr &true_val, 
                                                   const tfhe::EncBitsPtr &false_val) {
    auto result = std::make_shared<tfhe::TFHEEncryptedBits>(_bit_size);
    result->ciphertexts = new_gate_bootstrapping_ciphertext_array(_bit_size, _params);
    
    for (int i = 0; i < _bit_size; i++) {
        bootsMUX(&result->ciphertexts[i], 
                 &condition_bit->ciphertexts[0], // The 1-bit condition
                 &true_val->ciphertexts[i], 
                 &false_val->ciphertexts[i], 
                 _cloud_key);
    }

    return result;
}

tfhe::EncBitsPtr DecisionTreeTFHE::compare_greater_or_equal(const tfhe::EncBitsPtr &a, 
                                                            const tfhe::EncBitsPtr &b)
{    
    // The result needs 1 bit to store true or false
    auto result = std::make_shared<tfhe::TFHEEncryptedBits>(1);
    result->ciphertexts = new_gate_bootstrapping_ciphertext_array(1, _params);
    
    LweSample* carry = new_gate_bootstrapping_ciphertext_array(1, _params);
    LweSample* temp1 = new_gate_bootstrapping_ciphertext_array(1, _params);
    LweSample* temp2 = new_gate_bootstrapping_ciphertext_array(1, _params);
    
    // Initialize carry to 1 (for >= logic)
    bootsCONSTANT(carry, 1, _cloud_key);
    
    for (int i = 0; i < _bit_size; ++i) {
        // XNOR to check if bits are equal
        bootsXNOR(temp1, &a->ciphertexts[i], &b->ciphertexts[i], _cloud_key);
        
        // MUX: if bits are equal, pass the carry. If not, pass bit A.
        bootsMUX(temp2, temp1, carry, &a->ciphertexts[i], _cloud_key);
        
        // Update carry for the next iteration
        bootsCOPY(carry, temp2, _cloud_key);
    }
    
    // The final carry is the result of the GTE comparison
    bootsCOPY(&result->ciphertexts[0], carry, _cloud_key);
    
    delete_gate_bootstrapping_ciphertext_array(1, carry);
    delete_gate_bootstrapping_ciphertext_array(1, temp1);
    delete_gate_bootstrapping_ciphertext_array(1, temp2);
    
    return result;
}

tfhe::EncBitsPtr DecisionTreeTFHE::compare_equal(const tfhe::EncBitsPtr &a, 
                                                 const tfhe::EncBitsPtr &b)
{   
    // The result needs 1 bit to store true or false
    auto result = std::make_shared<tfhe::TFHEEncryptedBits>(1);
    result->ciphertexts = new_gate_bootstrapping_ciphertext_array(1, _params);
    
    LweSample* current_eq = new_gate_bootstrapping_ciphertext_array(1, _params);
    LweSample* temp = new_gate_bootstrapping_ciphertext_array(1, _params);
    
    // Initialize current_eq to 1 (true)
    bootsCONSTANT(current_eq, 1, _cloud_key);
    
    for (int i = 0; i < _bit_size; i++) {
        // XNOR to check if bits are equal
        bootsXNOR(temp, &a->ciphertexts[i], &b->ciphertexts[i], _cloud_key);
        
        // AND with current equality state
        LweSample* next_eq = new_gate_bootstrapping_ciphertext_array(1, _params);
        bootsAND(next_eq, current_eq, temp, _cloud_key);
        
        bootsCOPY(current_eq, next_eq, _cloud_key);
        delete_gate_bootstrapping_ciphertext_array(1, next_eq);
    }
    
    bootsCOPY(&result->ciphertexts[0], current_eq, _cloud_key);
    
    delete_gate_bootstrapping_ciphertext_array(1, current_eq);
    delete_gate_bootstrapping_ciphertext_array(1, temp);
    
    return result;
}

tfhe::EncBitsPtr DecisionTreeTFHE::evaluate_subtree(int node_idx,
                                                    const std::vector<tfhe::EncBitsPtr> &encrypted_features,
                                                    const std::vector<std::vector<double>> &leaf_classes)
{
    const auto& node = _tree_nodes[node_idx];

    if (node.type == NodeType::LEAF) {
        const auto& leaf_probs = leaf_classes[node.leaf_class];
        auto max_it = std::max_element(leaf_probs.begin(), leaf_probs.end());
        int class_id = std::distance(leaf_probs.begin(), max_it);
        
        return make_const_int(class_id);
    }

    tfhe::EncBitsPtr enc_threshold = make_const_int(static_cast<int32_t>(node.threshold_or_target));
    const tfhe::EncBitsPtr& enc_feature = encrypted_features[node.feature_index];

    tfhe::EncBitsPtr condition_bit;
    if (node.type == NodeType::GREATER_THAN) {
        condition_bit = compare_greater_or_equal(enc_feature, enc_threshold);
    } else {
        condition_bit = compare_equal(enc_feature, enc_threshold);
    }

    tfhe::EncBitsPtr left_result = evaluate_subtree(node.left_child, encrypted_features, leaf_classes);
    tfhe::EncBitsPtr right_result = evaluate_subtree(node.right_child, encrypted_features, leaf_classes);

    return homomorphic_mux(condition_bit, right_result, left_result);
}

} // namespace ccc
