#pragma once
#include <seal/seal.h>
#include <vector>
#include <memory>
#include <stdexcept>

namespace ccc {

enum class NodeType {
    LEAF,
    GREATER_THAN,
    EQUAL_TO
};

struct TreeNode {
    NodeType type;
    std::size_t feature_index;
    double threshold_or_target;
    int leaf_index; // Only used if type == LEAF
    
    // Indices in the array of nodes. -1 means no child.
    int left_child;
    int right_child;

    static TreeNode Leaf(int index) {
        return {NodeType::LEAF, 0, 0.0, index, -1, -1};
    }
    static TreeNode GreaterThan(std::size_t feat_idx, double threshold, int left, int right) {
        return {NodeType::GREATER_THAN, feat_idx, threshold, -1, left, right};
    }
    static TreeNode EqualTo(std::size_t feat_idx, double target, int left, int right) {
        return {NodeType::EQUAL_TO, feat_idx, target, -1, left, right};
    }
};

class DecisionTreeSeal {
public:
    DecisionTreeSeal(const seal::EncryptionParameters& parms, 
                     const seal::GaloisKeys& galois_keys,
                     const seal::RelinKeys& relin_keys,
                     const std::vector<TreeNode>& tree_nodes);

    // Predict evaluates all tree paths in parallel based on the encrypted features.
    seal::Ciphertext predict(const std::vector<seal::Ciphertext>& encrypted_features, 
                             const std::vector<std::vector<double>>& leaf_classes);

private:
    std::shared_ptr<seal::SEALContext> _context;
    seal::GaloisKeys _galois_keys;
    seal::RelinKeys _relin_keys;
    std::vector<TreeNode> _tree_nodes;
    std::shared_ptr<seal::Evaluator> _evaluator;
    std::shared_ptr<seal::CKKSEncoder> _encoder;

    // Evaluates Chebyshev approximation of the sign function for x > threshold.
    seal::Ciphertext eval_greater_than(const seal::Ciphertext& feature, double threshold);

    // Evaluates a bump function 1 - (x - target)^2.
    seal::Ciphertext eval_equal_to(const seal::Ciphertext& feature, double target);
    
    // Recursively evaluates paths.
    seal::Ciphertext evaluate_subtree(int node_index, 
                                      const std::vector<seal::Ciphertext>& encrypted_features, 
                                      seal::Ciphertext path_prob,
                                      const std::vector<std::vector<double>>& leaf_classes);
    
    // Helper to align ciphertext to a specific parms_id (level)
    void align_to_level(seal::Ciphertext& ct, seal::parms_id_type target_parms_id);
};

} // namespace ccc
