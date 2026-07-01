#include "DecisionTreeTFHE.hpp"
#include <stdexcept>
#include <algorithm>

namespace ccc {

DecisionTreeTFHE::DecisionTreeTFHE(std::shared_ptr<tfhe::TFHEBackend> backend, const std::vector<TreeNode>& tree_nodes, int bit_size)
    : _backend(backend), _tree_nodes(tree_nodes), _bit_size(bit_size)
{
}

tfhe::EncBitsPtr DecisionTreeTFHE::evaluate_subtree(int node_idx, const std::vector<tfhe::EncBitsPtr>& encrypted_features, const std::vector<std::vector<double>>& leaf_classes)
{
    const auto& node = _tree_nodes[node_idx];

    if (node.type == NodeType::LEAF) {
        const auto& leaf_probs = leaf_classes[node.leaf_index];
        auto max_it = std::max_element(leaf_probs.begin(), leaf_probs.end());
        int class_id = std::distance(leaf_probs.begin(), max_it);
        
        return _backend->encrypt_integer(class_id, _bit_size);
    }

    tfhe::EncBitsPtr enc_threshold = _backend->encrypt_integer(static_cast<int32_t>(node.threshold_or_target), _bit_size);
    const tfhe::EncBitsPtr& enc_feature = encrypted_features[node.feature_index];

    tfhe::EncBitsPtr condition_bit;
    if (node.type == NodeType::GREATER_THAN) {
        condition_bit = _backend->compare_greater_or_equal(enc_feature, enc_threshold);
    } else {
        condition_bit = _backend->compare_equal(enc_feature, enc_threshold);
    }

    tfhe::EncBitsPtr left_result = evaluate_subtree(node.left_child, encrypted_features, leaf_classes);
    tfhe::EncBitsPtr right_result = evaluate_subtree(node.right_child, encrypted_features, leaf_classes);

    // MUX: if condition_bit is 1 (True), select left_result, else right_result.
    // In cpp-real TreeNode GreaterThan convention:
    // Left child is usually the "True" branch.
    // Wait, let's verify. In `TreeNode.hpp`, GreaterThan has `left` and `right`.
    // In `DecisionTreeSeal.cpp`:
    // if `is_root`, `prob_right = b; prob_left = not_b`.
    // Oh, `b` is `eval_greater_than` result. So `prob_right` gets the True branch!
    // But `left_result = evaluate_subtree(left_child...)` uses `prob_left`.
    // This means True branch is `right_child`?
    // In `test_dt_seal.py`:
    // Tree: GreaterThan(0, 0.0, 1, 2)
    // Left is 1, Right is 2.
    // Test features [1.0, 1.0] goes to Right (node 2).
    // Because 1.0 > 0.0, so it goes Right! True = Right!
    // So condition_bit == 1 means we select right_result.
    // bootsMUX(result, condition, if_true, if_false).
    return _backend->homomorphic_mux(condition_bit, right_result, left_result);
}

tfhe::EncBitsPtr DecisionTreeTFHE::predict(const std::vector<tfhe::EncBitsPtr>& encrypted_features, const std::vector<std::vector<double>>& leaf_classes) {
    if (_tree_nodes.empty()) {
        throw std::invalid_argument("Tree is empty");
    }
    if (encrypted_features.empty()) {
        throw std::invalid_argument("No features provided");
    }
    
    return evaluate_subtree(0, encrypted_features, leaf_classes);
}

} // namespace ccc
