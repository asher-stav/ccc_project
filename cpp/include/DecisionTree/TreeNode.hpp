#pragma once
#include <cstddef>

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
    int leaf_class; // Only used if type == LEAF
    
    // Indices in the array of nodes. -1 means no child.
    int left_child;
    int right_child;

    static TreeNode Leaf(int leaf_cls) {
        return {NodeType::LEAF, 0, 0.0, leaf_cls, -1, -1};
    }
    static TreeNode GreaterThan(std::size_t feat_idx, double threshold, int left, int right) {
        return {NodeType::GREATER_THAN, feat_idx, threshold, -1, left, right};
    }
    static TreeNode EqualTo(std::size_t feat_idx, double target, int left, int right) {
        return {NodeType::EQUAL_TO, feat_idx, target, -1, left, right};
    }
};

} // namespace ccc
