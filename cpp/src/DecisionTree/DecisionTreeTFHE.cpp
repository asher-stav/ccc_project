#include "DecisionTreeTFHE.hpp"
#include <stdexcept>
#include <algorithm>

namespace ccc {

DecisionTreeTFHE::DecisionTreeTFHE(const TFheGateBootstrappingCloudKeySet* cloud_key,
                                   const std::vector<TreeNode>& tree_nodes, 
                                   int bit_size)
    : _cloud_key(cloud_key), _params(_cloud_key ? _cloud_key->params : nullptr),
      _tree_nodes(tree_nodes), _bit_size(bit_size) {
    if (_cloud_key == nullptr) {
        throw std::invalid_argument("Received null cloud key");
    }
    if (_cloud_key->params == nullptr) {
        throw std::invalid_argument("Received cloud key with null params");
    }
    if (_bit_size <= 0) {
        throw std::invalid_argument("Bits amount must be greater than zero");
    }
    if (_tree_nodes.empty()) {
        throw std::invalid_argument("Tree is empty");
    }
}

tfhe::EncBitsPtr DecisionTreeTFHE::predict(const std::vector<tfhe::EncBitsPtr>& encrypted_features) {
    if (encrypted_features.empty()) {
        throw std::invalid_argument("No features provided");
    }
    for (int i = 0; i < encrypted_features.size(); i++) {
        if (encrypted_features[i] == nullptr) {
            throw std::invalid_argument(std::string("Feature at index ") + std::to_string(i) + " is null");
        }
        if (encrypted_features[i]->ciphertexts == nullptr) {
            throw std::invalid_argument(std::string("Feature ciphertexts at index ") + std::to_string(i) + " is null");
        }
        if (encrypted_features[i]->num_bits != _bit_size) {
            throw std::invalid_argument(std::string("Expected bit size ") + std::to_string(_bit_size) + 
                                        std::string(" but got ") + std::to_string(encrypted_features[i]->num_bits) +
                                        std::string(" for feature at index ") + std::to_string(i));
        }
    }
    
    return evaluate_subtree(0, encrypted_features);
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

tfhe::EncBitsPtr DecisionTreeTFHE::compare_greater_than(const tfhe::EncBitsPtr &feature, 
                                                        double threshold) {
    long target = static_cast<long>(threshold);
    auto result = std::make_shared<tfhe::TFHEEncryptedBits>(1);
    result->ciphertexts = new_gate_bootstrapping_ciphertext_array(1, _params);

    LweSample* greater = new_gate_bootstrapping_ciphertext_array(1, _params);
    LweSample* equal = new_gate_bootstrapping_ciphertext_array(1, _params);
    LweSample* temp = new_gate_bootstrapping_ciphertext_array(1, _params);
    
    bootsCONSTANT(greater, 0, _cloud_key);
    bootsCONSTANT(equal, 1, _cloud_key);

    for (int i = _bit_size - 1; i >= 0; i--) {
        int bit_val = (target >> i) & 1;

        if (bit_val == 0) {
            // temp = equal AND feature[i]
            bootsAND(temp, equal, &feature->ciphertexts[i], _cloud_key);
            // greater = greater OR temp
            bootsOR(greater, greater, temp, _cloud_key);
            // equal = equal XOR temp
            bootsXOR(equal, equal, temp, _cloud_key);
        }
        else {
            // equal = equal AND feature[i]
            bootsAND(equal, equal, &feature->ciphertexts[i], _cloud_key);
        }
    }
    
    bootsCOPY(&result->ciphertexts[0], greater, _cloud_key);
    
    delete_gate_bootstrapping_ciphertext_array(1, greater);
    delete_gate_bootstrapping_ciphertext_array(1, equal);
    delete_gate_bootstrapping_ciphertext_array(1, temp);
    
    return result;
}

tfhe::EncBitsPtr DecisionTreeTFHE::compare_equal(const tfhe::EncBitsPtr &feature, 
                                                 double threshold)
{   
    long target = static_cast<long>(threshold);
    auto result = std::make_shared<tfhe::TFHEEncryptedBits>(1);
    result->ciphertexts = new_gate_bootstrapping_ciphertext_array(1, _params);
    
    LweSample* equal = new_gate_bootstrapping_ciphertext_array(1, _params);
    LweSample* temp = new_gate_bootstrapping_ciphertext_array(1, _params);
    
    bootsCONSTANT(equal, 1, _cloud_key);
    
    for (int i = _bit_size - 1; i >= 0; i--) {
        int bit_val = (target >> i) & 1;

        if (bit_val == 0) {
            // temp = equal AND feature[i]
            bootsAND(temp, equal, &feature->ciphertexts[i], _cloud_key);
            // equal = equal XOR temp
            bootsXOR(equal, equal, temp, _cloud_key);
        }
        else {
            // equal = equal AND feature[i]
            bootsAND(equal, equal, &feature->ciphertexts[i], _cloud_key);
        }
    }
    
    bootsCOPY(&result->ciphertexts[0], equal, _cloud_key);
    
    delete_gate_bootstrapping_ciphertext_array(1, equal);
    delete_gate_bootstrapping_ciphertext_array(1, temp);
    
    return result;
}

tfhe::EncBitsPtr DecisionTreeTFHE::evaluate_subtree(int node_idx,
                                                    const std::vector<tfhe::EncBitsPtr> &encrypted_features)
{
    const auto& node = _tree_nodes[node_idx];

    if (node.type == NodeType::LEAF) {
        return make_const_int(node.leaf_class);
    }

    const tfhe::EncBitsPtr& enc_feature = encrypted_features[node.feature_index];

    tfhe::EncBitsPtr condition_bit;
    if (node.type == NodeType::GREATER_THAN) {
        condition_bit = compare_greater_than(enc_feature, node.threshold_or_target);
    } else {
        condition_bit = compare_equal(enc_feature, node.threshold_or_target);
    }

    tfhe::EncBitsPtr left_result = evaluate_subtree(node.left_child, encrypted_features);
    tfhe::EncBitsPtr right_result = evaluate_subtree(node.right_child, encrypted_features);

    return homomorphic_mux(condition_bit, right_result, left_result);
}

} // namespace ccc
