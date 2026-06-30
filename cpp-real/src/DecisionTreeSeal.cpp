#include "DecisionTreeSeal.hpp"

namespace ccc {

DecisionTreeSeal::DecisionTreeSeal(const seal::EncryptionParameters& parms, 
                                   const seal::GaloisKeys& galois_keys,
                                   const seal::RelinKeys& relin_keys,
                                   const std::vector<TreeNode>& tree_nodes)
    : _galois_keys(galois_keys), _relin_keys(relin_keys), _tree_nodes(tree_nodes)
{
    _context = std::make_shared<seal::SEALContext>(parms);
    _evaluator = std::make_unique<seal::Evaluator>(*_context);
    _encoder = std::make_unique<seal::CKKSEncoder>(*_context);
}

void align_ciphertexts(seal::Ciphertext& a, seal::Ciphertext& b, std::shared_ptr<seal::SEALContext> context, seal::Evaluator& evaluator) {
    auto a_data = context->get_context_data(a.parms_id());
    auto b_data = context->get_context_data(b.parms_id());
    
    if (!a_data || !b_data) return;

    if (a_data->chain_index() > b_data->chain_index()) {
        evaluator.mod_switch_to_inplace(a, b.parms_id());
    } else if (b_data->chain_index() > a_data->chain_index()) {
        evaluator.mod_switch_to_inplace(b, a.parms_id());
    }
    
    // In CKKS, exact scale matching is strictly required before addition.
    // Floating point math causes tiny divergences in scales, so we force them to match.
    a.scale() = b.scale(); 
}

seal::Ciphertext DecisionTreeSeal::predict(const std::vector<seal::Ciphertext>& encrypted_features, const std::vector<std::vector<double>>& leaf_classes) {
    if (_tree_nodes.empty()) {
        throw std::invalid_argument("Tree is empty");
    }

    seal::Plaintext p_1;
    _encoder->encode(1.0, encrypted_features[0].parms_id(), encrypted_features[0].scale(), p_1);
    
    seal::Ciphertext root_prob; 
    return evaluate_subtree(0, encrypted_features, root_prob, leaf_classes);
}

seal::Ciphertext DecisionTreeSeal::eval_greater_than(const seal::Ciphertext& feature, double threshold) {
    // Chebyshev Approx-Minimax for sign(x) on [-1, 1]
    // S(z) = 0.5 + 0.75z - 0.25z^3
    seal::Ciphertext z;
    seal::Plaintext p_thresh;
    _encoder->encode(threshold, feature.parms_id(), feature.scale(), p_thresh);
    _evaluator->sub_plain(feature, p_thresh, z);

    // z^2
    seal::Ciphertext z_sq;
    _evaluator->square(z, z_sq);
    _evaluator->relinearize_inplace(z_sq, _relin_keys);
    _evaluator->rescale_to_next_inplace(z_sq);

    // z^3
    seal::Ciphertext z_down = z;
    align_ciphertexts(z_down, z_sq, _context, *_evaluator);
    
    seal::Ciphertext z_cb;
    _evaluator->multiply(z_sq, z_down, z_cb);
    _evaluator->relinearize_inplace(z_cb, _relin_keys);
    _evaluator->rescale_to_next_inplace(z_cb);

    // 0.75 * z
    seal::Ciphertext term1;
    seal::Ciphertext z_aligned = z;
    align_ciphertexts(z_aligned, z_cb, _context, *_evaluator);
    seal::Plaintext p_75;
    _encoder->encode(0.75, z_aligned.parms_id(), z_aligned.scale(), p_75);
    _evaluator->multiply_plain(z_aligned, p_75, term1);
    _evaluator->rescale_to_next_inplace(term1);

    // 0.25 * z^3
    seal::Ciphertext term2;
    seal::Plaintext p_25;
    _encoder->encode(0.25, z_cb.parms_id(), z_cb.scale(), p_25);
    _evaluator->multiply_plain(z_cb, p_25, term2);
    _evaluator->rescale_to_next_inplace(term2);

    // b = 0.75z - 0.25z^3
    align_ciphertexts(term1, term2, _context, *_evaluator);
    seal::Ciphertext b;
    _evaluator->sub(term1, term2, b);

    // b = b + 0.5
    seal::Plaintext p_5;
    _encoder->encode(0.5, b.parms_id(), b.scale(), p_5);
    _evaluator->add_plain_inplace(b, p_5);

    return b;
}

seal::Ciphertext DecisionTreeSeal::eval_equal_to(const seal::Ciphertext& feature, double target) {
    // Bump function for equality: 1.0 - (x - target)^2
    seal::Ciphertext z;
    seal::Plaintext p_target;
    _encoder->encode(target, feature.parms_id(), feature.scale(), p_target);
    _evaluator->sub_plain(feature, p_target, z);

    seal::Ciphertext z_sq;
    _evaluator->square(z, z_sq);
    _evaluator->relinearize_inplace(z_sq, _relin_keys);
    _evaluator->rescale_to_next_inplace(z_sq);

    seal::Ciphertext b;
    seal::Plaintext p_1;
    _encoder->encode(1.0, z_sq.parms_id(), z_sq.scale(), p_1);
    
    // b = 1.0 - z_sq
    _evaluator->negate(z_sq, b);
    _evaluator->add_plain_inplace(b, p_1);

    return b;
}

seal::Ciphertext DecisionTreeSeal::evaluate_subtree(int node_idx, const std::vector<seal::Ciphertext>& encrypted_features, seal::Ciphertext path_prob, const std::vector<std::vector<double>>& leaf_classes) {
    const auto& node = _tree_nodes[node_idx];

    // Is this the root node?
    bool is_root = (path_prob.size() == 0);

    if (node.type == NodeType::LEAF) {
        if (is_root) {
            throw std::runtime_error("Root leaf node not fully supported without encryptor");
        }
        
        std::vector<double> leaf_vector = leaf_classes[node.leaf_index];
        seal::Plaintext p_leaf;
        _encoder->encode(leaf_vector, path_prob.parms_id(), path_prob.scale(), p_leaf);
        seal::Ciphertext leaf_result;
        _evaluator->multiply_plain(path_prob, p_leaf, leaf_result);
        _evaluator->rescale_to_next_inplace(leaf_result);
        return leaf_result;
    }

    seal::Ciphertext b;
    if (node.type == NodeType::GREATER_THAN) {
        b = eval_greater_than(encrypted_features[node.feature_index], node.threshold_or_target);
    } else {
        b = eval_equal_to(encrypted_features[node.feature_index], node.threshold_or_target);
    }

    seal::Ciphertext prob_right;
    seal::Ciphertext prob_left;

    if (is_root) {
        prob_right = b;
        
        seal::Plaintext p_1;
        _encoder->encode(1.0, b.parms_id(), b.scale(), p_1);
        _evaluator->negate(b, prob_left);
        _evaluator->add_plain_inplace(prob_left, p_1);
    } else {
        align_ciphertexts(path_prob, b, _context, *_evaluator);
        
        _evaluator->multiply(path_prob, b, prob_right);
        _evaluator->relinearize_inplace(prob_right, _relin_keys);
        _evaluator->rescale_to_next_inplace(prob_right);

        seal::Ciphertext not_b;
        seal::Plaintext p_1;
        _encoder->encode(1.0, b.parms_id(), b.scale(), p_1);
        _evaluator->negate(b, not_b);
        _evaluator->add_plain_inplace(not_b, p_1);

        align_ciphertexts(path_prob, not_b, _context, *_evaluator);
        _evaluator->multiply(path_prob, not_b, prob_left);
        _evaluator->relinearize_inplace(prob_left, _relin_keys);
        _evaluator->rescale_to_next_inplace(prob_left);
    }

    seal::Ciphertext left_result = evaluate_subtree(node.left_child, encrypted_features, prob_left, leaf_classes);
    seal::Ciphertext right_result = evaluate_subtree(node.right_child, encrypted_features, prob_right, leaf_classes);

    align_ciphertexts(left_result, right_result, _context, *_evaluator);
    seal::Ciphertext sum_result;
    _evaluator->add(left_result, right_result, sum_result);
    return sum_result;
}

} // namespace ccc
