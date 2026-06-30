#include "DecisionTreeHelibBoolean.hpp"
#include <complex>
#include <stdexcept>

namespace ccc {

DecisionTreeHelibBoolean::DecisionTreeHelibBoolean(const helib::Context& context, const std::vector<TreeNode>& tree_nodes)
    : _context(context), _tree_nodes(tree_nodes)
{
}

helib::Ctxt DecisionTreeHelibBoolean::eval_greater_than(const helib::Ctxt& feature, double threshold) {
    // Logic gate for A > B is: A AND (NOT B)
    // Formula: A * (1 - B)
    helib::Ctxt result = feature;
    
    double not_threshold = 1.0 - threshold;
    std::vector<std::complex<double>> vec_not_thresh(_context.getEA().size(), not_threshold);
    helib::Ptxt<helib::CKKS> ptxt_not_thresh(_context, vec_not_thresh);
    
    result *= ptxt_not_thresh;
    
    return result;
}

helib::Ctxt DecisionTreeHelibBoolean::eval_equal_to(const helib::Ctxt& feature, double target) {
    // Logic gate for A == B is XNOR(A, B)
    // Formula: 1 - A - B + 2AB
    helib::Ctxt A = feature;
    
    std::vector<std::complex<double>> vec_B(_context.getEA().size(), target);
    helib::Ptxt<helib::CKKS> ptxt_B(_context, vec_B);

    helib::Ctxt AB = A;
    AB *= ptxt_B; // A*B
    
    helib::Ctxt two_AB = AB;
    two_AB += AB; // 2AB
    
    helib::Ctxt result = two_AB;
    result -= A; // 2AB - A
    result -= ptxt_B; // 2AB - A - B
    
    std::vector<std::complex<double>> vec_1(_context.getEA().size(), 1.0);
    helib::Ptxt<helib::CKKS> ptxt_1(_context, vec_1);
    
    result += ptxt_1; // 1 - A - B + 2AB
    
    return result;
}

helib::Ctxt DecisionTreeHelibBoolean::evaluate_subtree(
    int node_idx, 
    const std::vector<helib::Ctxt>& encrypted_features, 
    const std::vector<std::vector<double>>& leaf_classes)
{
    const auto& node = _tree_nodes[node_idx];

    if (node.type == NodeType::LEAF) {
        std::vector<double> leaf_vector = leaf_classes[node.leaf_index];
        std::vector<std::complex<double>> cplx_leaf(leaf_vector.begin(), leaf_vector.end());
        cplx_leaf.resize(_context.getEA().size(), 0.0);
        
        helib::Ptxt<helib::CKKS> p_leaf(_context, cplx_leaf);
        
        // Zero out a ciphertext and add the leaf plaintext
        helib::Ctxt leaf_result = encrypted_features[0];
        std::vector<std::complex<double>> vec_0(_context.getEA().size(), 0.0);
        helib::Ptxt<helib::CKKS> p_0(_context, vec_0);
        leaf_result *= p_0;
        
        leaf_result += p_leaf;
        return leaf_result;
    }

    helib::Ctxt S = encrypted_features[0]; // dummy init
    if (node.type == NodeType::GREATER_THAN) {
        S = eval_greater_than(encrypted_features[node.feature_index], node.threshold_or_target);
    } else {
        S = eval_equal_to(encrypted_features[node.feature_index], node.threshold_or_target);
    }

    helib::Ctxt left_result = evaluate_subtree(node.left_child, encrypted_features, leaf_classes);
    helib::Ctxt right_result = evaluate_subtree(node.right_child, encrypted_features, leaf_classes);

    // MUX(S, left, right) = S * right + (1 - S) * left
    // Evaluated more efficiently as: S * (right - left) + left
    
    helib::Ctxt diff = right_result;
    diff -= left_result; // right - left
    
    helib::Ctxt S_diff = S;
    S_diff.multiplyBy(diff); // S * (right - left)
    
    helib::Ctxt mux_result = S_diff;
    mux_result += left_result; // S * (right - left) + left
    
    return mux_result;
}

helib::Ctxt DecisionTreeHelibBoolean::predict(const std::vector<helib::Ctxt>& encrypted_features, const std::vector<std::vector<double>>& leaf_classes) {
    if (_tree_nodes.empty()) {
        throw std::invalid_argument("Tree is empty");
    }
    
    return evaluate_subtree(0, encrypted_features, leaf_classes);
}

} // namespace ccc
