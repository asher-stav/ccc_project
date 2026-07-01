#pragma once

#include <helib/helib.h>
#include <vector>
#include <optional>
#include "TreeNode.hpp"

namespace ccc {

class DecisionTreeHelib {
public:
    DecisionTreeHelib(const helib::Context& context, const std::vector<TreeNode>& tree_nodes);

    helib::Ctxt predict(
        const std::vector<helib::Ctxt>& encrypted_features, 
        const std::vector<std::vector<double>>& leaf_classes);

private:
    const helib::Context& _context;
    std::vector<TreeNode> _tree_nodes;

    helib::Ctxt eval_greater_than(const helib::Ctxt& feature, double threshold);
    helib::Ctxt eval_equal_to(const helib::Ctxt& feature, double target);
    
    helib::Ctxt evaluate_subtree(
        int node_idx, 
        const std::vector<helib::Ctxt>& encrypted_features, 
        std::optional<helib::Ctxt> path_prob,
        const std::vector<std::vector<double>>& leaf_classes);
};

} // namespace ccc
