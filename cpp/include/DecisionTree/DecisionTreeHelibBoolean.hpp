#pragma once

#include <helib/helib.h>
#include <vector>

#include "TreeNode.hpp"

namespace ccc {

class DecisionTreeHelibBoolean {
public:
    DecisionTreeHelibBoolean(const helib::Context& context, 
                             const std::vector<TreeNode>& tree_nodes, 
                             int classes_num,
                             long num_bits = 20);

    helib::Ctxt predict(
        const std::vector<std::vector<helib::Ctxt>>& encrypted_features_bits);

private:
    const helib::Context& _context;
    std::vector<TreeNode> _tree_nodes;
    int _classes_num;
    long _num_bits;
    helib::Ctxt eval_greater_than(const std::vector<helib::Ctxt>& feature_bits, double threshold);
    helib::Ctxt eval_equal_to(const std::vector<helib::Ctxt>& feature_bits, double target);
    
    helib::Ctxt evaluate_subtree(int node_idx, 
                                 const std::vector<std::vector<helib::Ctxt>>& encrypted_features_bits);
};

} // namespace ccc
