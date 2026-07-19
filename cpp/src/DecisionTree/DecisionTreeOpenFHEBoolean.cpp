#include "DecisionTreeOpenFHEBoolean.hpp"
#include <stdexcept>

namespace ccc {
namespace {

thread_local int32_t g_lut_threshold = 0;

} // namespace

DecisionTreeOpenFHEBoolean::DecisionTreeOpenFHEBoolean(
    lbcrypto::BinFHEContext context, 
    const std::vector<OpenFHETreeNode>& tree_nodes)
    : _context(context), _tree_nodes(tree_nodes)
{
}

std::vector<lbcrypto::LWECiphertext> DecisionTreeOpenFHEBoolean::predict(
    const std::vector<lbcrypto::LWECiphertext>& encrypted_features)
{
    if (_tree_nodes.empty()) {
        throw std::invalid_argument("Tree node list is empty.");
    }
    if (encrypted_features.empty()) {
        throw std::invalid_argument("No encrypted features provided.");
    }
    return evaluate_subtree(0, encrypted_features);
}

std::vector<lbcrypto::LWECiphertext> DecisionTreeOpenFHEBoolean::evaluate_subtree(
    int node_idx,
    const std::vector<lbcrypto::LWECiphertext>& encrypted_features)
{
    const auto& node = _tree_nodes[node_idx];
    const uint32_t p = 16;

    if (node.type == OpenFHENodeType::LEAF) {
        return node.leaf_index;
    }

    // 1. Set the global threshold variable for THIS node immediately
    g_lut_threshold = static_cast<int32_t>(node.threshold_or_target);
    
    const auto& f_ct = encrypted_features[node.feature_index];
    lbcrypto::LWECiphertext condition_bit;

    // 2. Generate the LUT and evaluate the function BEFORE recursing down to children.
    // This ensures g_lut_threshold is untouched when the function pointer executes.
    if (node.type == OpenFHENodeType::GREATER_THAN) {
        auto local_gt_func = [](lbcrypto::NativeInteger val, lbcrypto::NativeInteger) -> lbcrypto::NativeInteger {
            return (static_cast<int32_t>(val.ConvertToInt()) > g_lut_threshold) ? 
                    lbcrypto::NativeInteger{1} : lbcrypto::NativeInteger{0};
        };
        auto lut = _context.GenerateLUTviaFunction(local_gt_func, p);
        condition_bit = _context.EvalFunc(f_ct, lut);
    }
    else if (node.type == OpenFHENodeType::EQUAL_TO) {
        auto local_eq_func = [](lbcrypto::NativeInteger val, lbcrypto::NativeInteger) -> lbcrypto::NativeInteger {
            return (static_cast<int32_t>(val.ConvertToInt()) == g_lut_threshold) ? 
                    lbcrypto::NativeInteger{1} : lbcrypto::NativeInteger{0};
        };
        auto lut = _context.GenerateLUTviaFunction(local_eq_func, p);
        condition_bit = _context.EvalFunc(f_ct, lut);
    }
    // 3. Now that condition_bit is safely stored on the local stack frame, 
    // it is completely safe to recurse deeper and let child nodes overwrite g_lut_threshold.
    std::vector<lbcrypto::LWECiphertext> left_result = evaluate_subtree(node.left_child, encrypted_features);
    std::vector<lbcrypto::LWECiphertext> right_result = evaluate_subtree(node.right_child, encrypted_features);

    // 4. Run the final MUX combination step
    std::vector<lbcrypto::LWECiphertext> output(left_result.size());
    for (int i = 0; i < left_result.size(); ++i) {
        std::vector<lbcrypto::LWECiphertext> mux_inputs = {left_result[i], right_result[i], condition_bit};
        output[i] = _context.EvalBinGate(lbcrypto::CMUX, mux_inputs);
    }
    return output;
}

} // namespace ccc