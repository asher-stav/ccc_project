#pragma once
#include <seal/seal.h>
#include <vector>
#include <memory>
#include <stdexcept>

#include "TreeNode.hpp"

namespace ccc {

class DecisionTreeSeal {
public:
    DecisionTreeSeal(const seal::EncryptionParameters& parms, 
                     const seal::GaloisKeys& galois_keys,
                     const seal::RelinKeys& relin_keys,
                     const std::vector<TreeNode>& tree_nodes);

    // Performs prediction by evaluating all tree paths based on the encrypted features
    seal::Ciphertext predict(const std::vector<seal::Ciphertext>& encrypted_features, 
                             const std::vector<std::vector<double>>& leaf_classes);

private:
    std::shared_ptr<seal::SEALContext> _context;
    seal::GaloisKeys _galois_keys;
    seal::RelinKeys _relin_keys;
    std::vector<TreeNode> _tree_nodes;
    std::shared_ptr<seal::Evaluator> _evaluator;
    std::shared_ptr<seal::CKKSEncoder> _encoder;

    // Evaluates Chebyshev approximation of the sign function for x > threshold
    seal::Ciphertext eval_greater_than(const seal::Ciphertext& feature, double threshold);

    // Evaluates a bump function 1 - (x - target)^2
    seal::Ciphertext eval_equal_to(const seal::Ciphertext& feature, double target);
    
    seal::Ciphertext evaluate_subtree(int node_index, 
                                      const std::vector<seal::Ciphertext>& encrypted_features, 
                                      seal::Ciphertext path_prob,
                                      const std::vector<std::vector<double>>& leaf_classes);
};

} // namespace ccc
