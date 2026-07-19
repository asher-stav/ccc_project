#pragma once

#include "binfhecontext.h"
#include <vector>
#include <string>

namespace ccc {

enum class OpenFHENodeType {
    LEAF,
    GREATER_THAN,
    EQUAL_TO
};

struct OpenFHETreeNode {
    OpenFHENodeType type;
    int feature_index;
    double threshold_or_target;
    int left_child;
    int right_child;
    std::vector<lbcrypto::LWECiphertext> leaf_index; // Valid if type == LEAF

    static OpenFHETreeNode GreaterThan(int feat_idx, double thresh, int left, int right) {
        return {OpenFHENodeType::GREATER_THAN, feat_idx, thresh, left, right, {}};
    }

    static OpenFHETreeNode EqualTo(int feat_idx, double target, int left, int right) {
        return {OpenFHENodeType::EQUAL_TO, feat_idx, target, left, right, {}};
    }

    static OpenFHETreeNode Leaf(std::vector<lbcrypto::LWECiphertext> leaf_idx) {
        return {OpenFHENodeType::LEAF, -1, 0.0, -1, -1, leaf_idx};
    }
};

class DecisionTreeOpenFHEBoolean {
public:
    /**
     * @brief Constructor mirroring the HElib structure exactly.
     */
    DecisionTreeOpenFHEBoolean(lbcrypto::BinFHEContext context, const std::vector<OpenFHETreeNode>& tree_nodes);

    /**
     * @brief Computes oblivious prediction over the node topology array layout.
     */
    std::vector<lbcrypto::LWECiphertext> predict(
        const std::vector<lbcrypto::LWECiphertext>& encrypted_features);

private:
    lbcrypto::BinFHEContext _context;
    std::vector<OpenFHETreeNode> _tree_nodes;

    std::vector<lbcrypto::LWECiphertext> evaluate_subtree(
        int node_idx,
        const std::vector<lbcrypto::LWECiphertext>& encrypted_features);
};

} // namespace ccc