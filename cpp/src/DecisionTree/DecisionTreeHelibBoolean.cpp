#include "DecisionTreeHelibBoolean.hpp"
#include <stdexcept>

namespace ccc {

DecisionTreeHelibBoolean::DecisionTreeHelibBoolean(const helib::Context& context, 
    const std::vector<TreeNode>& tree_nodes, long num_bits):
    _context(context), _tree_nodes(tree_nodes), _num_bits(num_bits) {
    if (_tree_nodes.empty()) {
        throw std::invalid_argument("Tree is empty");
    }
}

helib::Ctxt DecisionTreeHelibBoolean::predict(const std::vector<std::vector<helib::Ctxt>>& encrypted_features_bits, 
    const std::vector<std::vector<double>>& leaf_classes) {
    if (encrypted_features_bits.empty()) {
        throw std::invalid_argument("No features provided");
    }
    
    return evaluate_subtree(0, encrypted_features_bits, leaf_classes);
}

helib::Ctxt DecisionTreeHelibBoolean::eval_greater_than(const std::vector<helib::Ctxt>& feature_bits, double threshold) {
    if (feature_bits.empty()) {
        throw std::invalid_argument("Feature bits empty");
    }

    long eaSize = _context.getEA().size();
    
    // Convert threshold to long for bitwise comparison
    long target = static_cast<long>(threshold);
    long n_bits = feature_bits.size();
    
    // Initialize greater to 0 and equal_cum to 1
    // We can do this by taking feature_bits[0] and multiplying by 0
    helib::Ctxt greater = feature_bits[0];
    std::vector<long> vec_0(eaSize, 0);
    helib::Ptxt<helib::BGV> ptxt_0(_context, vec_0);
    greater *= ptxt_0; // greater = 0
    
    helib::Ctxt equal_acc = greater;
    std::vector<long> vec_1(eaSize, 1);
    helib::Ptxt<helib::BGV> ptxt_1(_context, vec_1);
    equal_acc += ptxt_1; // equal_acc = 1
    
    // Iterate from MSB to LSB
    for (long i = n_bits - 1; i >= 0; i--) {
        long bit_val = (target >> i) & 1;
        const helib::Ctxt& A_i = feature_bits[i];
        
        if (bit_val == 0) {
            // temp = equal_acc * A_i
            helib::Ctxt temp = equal_acc;
            temp.multiplyBy(A_i);
            
            // greater += temp (XOR addition)
            greater += temp;
            
            // equal_acc += temp (equivalent to equal_acc = equal_acc * (1 + A_i) mod 2)
            equal_acc += temp;
        } else {
            // equal_acc = equal_acc * A_i
            equal_acc.multiplyBy(A_i);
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
    
    helib::Ctxt equal_acc = feature_bits[0];
    std::vector<long> vec_0(eaSize, 0);
    helib::Ptxt<helib::BGV> ptxt_0(_context, vec_0);
    equal_acc *= ptxt_0; // equal_acc = 0
    
    std::vector<long> vec_1(eaSize, 1);
    helib::Ptxt<helib::BGV> ptxt_1(_context, vec_1);
    equal_acc += ptxt_1; // equal_acc = 1
    
    for (long i = n_bits - 1; i >= 0; i--) {
        long bit_val = (target >> i) & 1;
        const helib::Ctxt& A_i = feature_bits[i];
        
        if (bit_val == 0) {
            // equal_acc = equal_acc * (1 + A_i) = equal_acc + equal_acc * A_i
            helib::Ctxt temp = equal_acc;
            temp.multiplyBy(A_i);
            equal_acc += temp;
        } else {
            equal_acc.multiplyBy(A_i);
        }
    }
    
    return equal_acc;
}

helib::Ctxt DecisionTreeHelibBoolean::evaluate_subtree(
    int node_idx, 
    const std::vector<std::vector<helib::Ctxt>>& encrypted_features_bits, 
    const std::vector<std::vector<double>>& leaf_classes)
{
    long eaSize = _context.getEA().size();
    const auto& node = _tree_nodes[node_idx];

    if (node.type == NodeType::LEAF) {
        std::vector<double> leaf_vector = leaf_classes[node.leaf_class];
        // Convert double leaf values to long for BGV mod 2
        std::vector<long> long_leaf;
        for (double d : leaf_vector) {
            long_leaf.push_back(static_cast<long>(d));
        }
        long_leaf.resize(eaSize, 0);
        
        helib::Ptxt<helib::BGV> p_leaf(_context, long_leaf);
        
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

    helib::Ctxt left_result = evaluate_subtree(node.left_child, encrypted_features_bits, leaf_classes);
    helib::Ctxt right_result = evaluate_subtree(node.right_child, encrypted_features_bits, leaf_classes);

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
