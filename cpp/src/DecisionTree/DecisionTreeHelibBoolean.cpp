#include "DecisionTreeHelibBoolean.hpp"
#include <stdexcept>

namespace ccc {

DecisionTreeHelibBoolean::DecisionTreeHelibBoolean(const helib::Context& context, 
                                                   const std::vector<TreeNode>& tree_nodes, 
                                                   int classes_num,
                                                   long num_bits):
    _context(context), _tree_nodes(tree_nodes), _classes_num(classes_num), _num_bits(num_bits) {
    if (_num_bits<= 0) {
        throw std::invalid_argument("Bits amount must be greater than zero");
    }
    if (_tree_nodes.empty()) {
        throw std::invalid_argument("Tree is empty");
    }
}

helib::Ctxt DecisionTreeHelibBoolean::predict(const std::vector<std::vector<helib::Ctxt>>& encrypted_features_bits) {
    if (encrypted_features_bits.empty()) {
        throw std::invalid_argument("No features provided");
    }
    for (int i = 0; i < encrypted_features_bits.size(); i++) {
        if (encrypted_features_bits[i].size() != _num_bits) {
            throw std::invalid_argument(std::string("Expected bits num ") + std::to_string(_num_bits) + 
                                        std::string(" but got ") + std::to_string(encrypted_features_bits[i].size()) +
                                        std::string(" for feature at index ") + std::to_string(i));
        }
    }
    
    return evaluate_subtree(0, encrypted_features_bits);
}

helib::Ctxt DecisionTreeHelibBoolean::eval_greater_than(const std::vector<helib::Ctxt>& feature_bits, double threshold) {
    if (feature_bits.empty()) {
        throw std::invalid_argument("Feature bits empty");
    }

    long eaSize = _context.getEA().size();
    
    long target = static_cast<long>(threshold);
    long n_bits = feature_bits.size();
    
    // Initialize greater to 0 and equal_acc to 1
    helib::Ctxt greater = feature_bits[0];
    std::vector<long> vec_0(eaSize, 0);
    helib::Ptxt<helib::BGV> ptxt_0(_context, vec_0);
    greater *= ptxt_0; // greater = 0
    
    helib::Ctxt equal = greater;
    std::vector<long> vec_1(eaSize, 1);
    helib::Ptxt<helib::BGV> ptxt_1(_context, vec_1);
    equal += ptxt_1; // equal = 1
    
    for (long i = n_bits - 1; i >= 0; i--) {
        long bit_val = (target >> i) & 1;
        const helib::Ctxt& A_i = feature_bits[i];
        
        if (bit_val == 0) {
            // temp = equal AND feature[i]
            helib::Ctxt temp = equal;
            temp.multiplyBy(A_i);
            
            // greater = greater XOR temp
            greater += temp;
            
            // equal = equal XOR temp (equivalent to equal = equal * (1 + A_i) mod 2)
            equal += temp;
        } else {
            // equal = equal * feature[i]
            equal.multiplyBy(A_i);
        }
    }
    
    return greater;
}

helib::Ctxt DecisionTreeHelibBoolean::eval_equal_to(const std::vector<helib::Ctxt>& feature_bits, double threshold) {
    if (feature_bits.empty()) {
        throw std::invalid_argument("Feature bits empty");
    }
    
    long eaSize = _context.getEA().size();
    long target = static_cast<long>(threshold);
    long n_bits = feature_bits.size();
    
    helib::Ctxt equal = feature_bits[0];
    std::vector<long> vec_0(eaSize, 0);
    helib::Ptxt<helib::BGV> ptxt_0(_context, vec_0);
    equal *= ptxt_0; // equal = 0
    
    std::vector<long> vec_1(eaSize, 1);
    helib::Ptxt<helib::BGV> ptxt_1(_context, vec_1);
    equal += ptxt_1; // equal = 1
    
    for (long i = n_bits - 1; i >= 0; i--) {
        long bit_val = (target >> i) & 1;
        const helib::Ctxt& A_i = feature_bits[i];
        
        if (bit_val == 0) {
            // temp = equal AND feature[i]
            helib::Ctxt temp = equal;
            temp.multiplyBy(A_i);
            // equal = equal XOR temp
            equal += temp;
        } else {
            // equal = equal AND faeture[i]
            equal.multiplyBy(A_i);
        }
    }
    
    return equal;
}

helib::Ctxt DecisionTreeHelibBoolean::evaluate_subtree(
    int node_idx, 
    const std::vector<std::vector<helib::Ctxt>>& encrypted_features_bits)
{
    long eaSize = _context.getEA().size();
    const auto& node = _tree_nodes[node_idx];

    if (node.type == NodeType::LEAF) {
        std::vector<long> leaf_classes(_classes_num, 0);
        leaf_classes[node.leaf_class] = 1;
        leaf_classes.resize(eaSize, 0);
        
        helib::Ptxt<helib::BGV> p_leaf(_context, leaf_classes);
        
        // Zero out a ciphertext and add the leaf plaintext
        // helib::Ctxt requires initialization, so a temporary value is provided
        helib::Ctxt leaf_result = encrypted_features_bits[0][0];
        std::vector<long> vec_0(eaSize, 0);
        helib::Ptxt<helib::BGV> p_0(_context, vec_0);
        leaf_result *= p_0; // zero leaf_result
        
        leaf_result += p_leaf;
        return leaf_result;
    }

    // temporary value initialization
    helib::Ctxt S = encrypted_features_bits[0][0];
    if (node.type == NodeType::GREATER_THAN) {
        S = eval_greater_than(encrypted_features_bits[node.feature_index], node.threshold_or_target);
    } else {
        S = eval_equal_to(encrypted_features_bits[node.feature_index], node.threshold_or_target);
    }

    helib::Ctxt left_result = evaluate_subtree(node.left_child, encrypted_features_bits);
    helib::Ctxt right_result = evaluate_subtree(node.right_child, encrypted_features_bits);

    // MUX(S, left, right) in Mod 2 arithmetic:
    // S * (Right + Left) + Left
    
    helib::Ctxt diff = right_result;
    diff += left_result; // Right + Left (equivalent to Right - Left mod 2)
    
    helib::Ctxt S_diff = S;
    S_diff.multiplyBy(diff); // S * (Right + Left)
    
    helib::Ctxt mux_result = S_diff;
    mux_result += left_result; // S * (Right + Left) + Left
    
    return mux_result;
}

} // namespace ccc
