#pragma once

#include "TFHEBackend.hpp"
#include "TreeNode.hpp"
#include <vector>
#include <memory>

namespace ccc {

class DecisionTreeTFHE {
public:
    DecisionTreeTFHE(std::shared_ptr<tfhe::TFHEBackend> backend, const std::vector<TreeNode>& tree_nodes, int bit_size = 20);

    // Predict evaluates the tree topology using encrypted features
    tfhe::EncBitsPtr predict(const std::vector<tfhe::EncBitsPtr>& encrypted_features, const std::vector<std::vector<double>>& leaf_classes);

private:
    std::shared_ptr<tfhe::TFHEBackend> _backend;
    std::vector<TreeNode> _tree_nodes;
    int _bit_size;

    tfhe::EncBitsPtr evaluate_subtree(int node_idx, const std::vector<tfhe::EncBitsPtr>& encrypted_features, const std::vector<std::vector<double>>& leaf_classes);
};

} // namespace ccc
