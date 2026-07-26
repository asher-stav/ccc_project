#include "DecisionTreeHelib.hpp"
#include <complex>
#include <stdexcept>

namespace ccc {

DecisionTreeHelib::DecisionTreeHelib(const helib::Context& context, 
                                     const std::vector<TreeNode>& tree_nodes,
                                     int classes_num)
    : _context(context), _tree_nodes(tree_nodes), _classes_num(classes_num) {
    if (_tree_nodes.empty()) {
        throw std::invalid_argument("Tree is empty");
    }
}

helib::Ctxt DecisionTreeHelib::predict(const std::vector<helib::Ctxt>& encrypted_features) {
    if (encrypted_features.empty()) {
        throw std::invalid_argument("No features provided");
    }
    
    return evaluate_subtree(0, encrypted_features, std::nullopt);
}

helib::Ctxt DecisionTreeHelib::eval_greater_than(const helib::Ctxt& feature, double threshold) {
    long eaSize = _context.getEA().size();
    helib::Ctxt z = feature;
    
    // z = feature - threshold
    std::vector<std::complex<double>> vec_thresh(eaSize, threshold);
    helib::Ptxt<helib::CKKS> ptxt_thresh(_context, vec_thresh);
    z -= ptxt_thresh;
    
    // Polynomial Composition: f(z) = 1.5*z - 0.5*z^3
    helib::Ctxt z_cubed = z;
    z_cubed.multiplyBy(z);
    z_cubed.multiplyBy(z);
    
    // 0.75 * z
    helib::Ctxt term1 = z;
    std::vector<std::complex<double>> vec_0_75(eaSize, 0.75);
    helib::Ptxt<helib::CKKS> ptxt_0_75(_context, vec_0_75);
    term1 *= ptxt_0_75;
    
    // 0.25 * z^3
    helib::Ctxt term2 = z_cubed;
    std::vector<std::complex<double>> vec_0_25(eaSize, 0.25);
    helib::Ptxt<helib::CKKS> ptxt_0_25(_context, vec_0_25);
    term2 *= ptxt_0_25;
    
    // z = 0.75*z - 0.25*z^3
    z = term1;
    z -= term2;
    
    // p = z + 0.5
    std::vector<std::complex<double>> vec_0_5(eaSize, 0.5);
    helib::Ptxt<helib::CKKS> ptxt_0_5(_context, vec_0_5);
    z += ptxt_0_5;

    return z;
}

helib::Ctxt DecisionTreeHelib::eval_equal_to(const helib::Ctxt& feature, double target) {
    long eaSize = _context.getEA().size();
    helib::Ctxt z = feature;
    
    // z = feature - target
    std::vector<std::complex<double>> vec_target(eaSize, target);
    helib::Ptxt<helib::CKKS> ptxt_target(_context, vec_target);
    z -= ptxt_target;
    
    // z_sq = z^2
    helib::Ctxt z_sq = z;
    z_sq.multiplyBy(z);
    
    // b = 1.0 - z_sq
    std::vector<std::complex<double>> vec_1(eaSize, 1.0);
    helib::Ptxt<helib::CKKS> ptxt_1(_context, vec_1);
    
    helib::Ctxt b = z_sq;
    b.negate();
    b += ptxt_1;
    
    return b;
}

helib::Ctxt DecisionTreeHelib::evaluate_subtree(
    int node_idx, 
    const std::vector<helib::Ctxt>& encrypted_features, 
    std::optional<helib::Ctxt> path_prob) {
    const auto& node = _tree_nodes[node_idx];
    bool is_root = !path_prob.has_value();

    if (node.type == NodeType::LEAF) {
        if (is_root) {
            throw std::runtime_error("Root leaf node not fully supported without encryptor");
        }

        std::vector<double> leaf_vector(_classes_num, 0);
        leaf_vector[node.leaf_class] = 1;
        std::vector<std::complex<double>> cplx_leaf(leaf_vector.begin(), leaf_vector.end());
        // Pad to slot count if needed
        cplx_leaf.resize(_context.getEA().size(), 0.0);
        
        helib::Ptxt<helib::CKKS> p_leaf(_context, cplx_leaf);
        
        helib::Ctxt leaf_result = path_prob.value();
        leaf_result *= p_leaf;
        return leaf_result;
    }

    // helib:Ctxt has no default constructor, so a temporary
    // values is provided
    helib::Ctxt b = encrypted_features[0]; 
    if (node.type == NodeType::GREATER_THAN) {
        b = eval_greater_than(encrypted_features[node.feature_index], node.threshold_or_target);
    } else {
        b = eval_equal_to(encrypted_features[node.feature_index], node.threshold_or_target);
    }

    helib::Ctxt prob_right = b;
    helib::Ctxt prob_left = b;
    // calculate (1 - b)
    std::vector<std::complex<double>> vec_1(_context.getEA().size(), 1.0);
    helib::Ptxt<helib::CKKS> p_1(_context, vec_1);
    helib::Ctxt not_b = b;
    not_b.negate();
    not_b += p_1;

    if (is_root) {
        prob_right = b;
        prob_left = not_b;
    } else {
        prob_right = path_prob.value();
        prob_right.multiplyBy(b);

        prob_left = path_prob.value();
        prob_left.multiplyBy(not_b);
    }

    helib::Ctxt left_result = evaluate_subtree(node.left_child, encrypted_features, prob_left);
    helib::Ctxt right_result = evaluate_subtree(node.right_child, encrypted_features, prob_right);

    helib::Ctxt sum_result = left_result;
    sum_result += right_result;
    
    return sum_result;
}

} // namespace ccc
