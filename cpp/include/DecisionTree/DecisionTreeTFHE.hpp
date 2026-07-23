#pragma once

#include <vector>
#include <memory>

#include "TFHEBackend.hpp"
#include "TreeNode.hpp"

namespace ccc {

class DecisionTreeTFHE {
public:
    DecisionTreeTFHE(const TFheGateBootstrappingCloudKeySet* cloud_key,
                     const std::vector<TreeNode>& tree_nodes, 
                     int bit_size = 20);

    tfhe::EncBitsPtr predict(const std::vector<tfhe::EncBitsPtr>& encrypted_features, 
                             const std::vector<std::vector<double>>& leaf_classes);

private:
    const TFheGateBootstrappingCloudKeySet* _cloud_key;
    const TFheGateBootstrappingParameterSet* _params;
    std::vector<TreeNode> _tree_nodes;
    int _bit_size;

    tfhe::EncBitsPtr make_const_int(int value) const;

    tfhe::EncBitsPtr homomorphic_mux(const tfhe::EncBitsPtr& condition_bit, 
                                     const tfhe::EncBitsPtr& true_val, 
                                     const tfhe::EncBitsPtr& false_val);
    tfhe::EncBitsPtr compare_greater_or_equal(const tfhe::EncBitsPtr& a, 
                                     const tfhe::EncBitsPtr& b);
    tfhe::EncBitsPtr compare_equal(const tfhe::EncBitsPtr& a, 
                                     const tfhe::EncBitsPtr& b);

    tfhe::EncBitsPtr evaluate_subtree(int node_idx, 
                                      const std::vector<tfhe::EncBitsPtr>& encrypted_features, 
                                      const std::vector<std::vector<double>>& leaf_classes);
};

} // namespace ccc
